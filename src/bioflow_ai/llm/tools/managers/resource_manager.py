# ruff: noqa: RUF001
import asyncio
import shutil
from contextlib import suppress
from typing import Any, Optional

from anyio import Path as AsyncPath
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

import bioflow_ai.crud.resource.bio_db as db_crud
from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import project_file_mapping as project_file_mapping_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.infrastructure.containers import remove_containers_by_label
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.context import BioDbCreatorContext, ProjectContext
from bioflow_ai.llm.states import BuildEdge, BuildNode
from bioflow_ai.llm.tools.bio_db import BIODB_SESSION_LABEL_KEY
from bioflow_ai.llm.workflow_builder.drafts import snapshot_active_workflow
from bioflow_ai.llm.workflow_builder.graphs import workflow_document
from bioflow_ai.llm.workflow_builder.node_ids import allocate_node_id
from bioflow_ai.schemas.workflow_nodes import RESOURCES
from bioflow_ai.services.resource import bio_db as db_service
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.services.workflow.validation.adapters import bind_candidate_edges
from bioflow_ai.utils.file.paths import to_safe_path_segment
from bioflow_ai.utils.formatters import (
    format_marker_registry,
    format_validation_error,
    manager_help_command,
    node_formatter,
)
from bioflow_ai.utils.llm.artifacts import latest_tool_artifact


class SearchDbSchema(BaseModel):
    """Search for biological databases by keyword."""

    query: str = Field(
        description='Keyword for search. Can be the tool that uses this database (e.g., Kraken2), or the name of this database (e.g., nr or eggnog).'
    )


class CreateDbSchema(BaseModel):
    """Add a new biological database to be downloaded."""

    name: str = Field(description='The name of the database to be added.')
    description: str = Field(
        description='A functional description of the database, including its application scenarios and the tools that may be used with it.'
    )
    query: str = Field(
        description='Specific requirement descriptions, the task of creating database is assigned to a sub-agent. You need to provide a detailed description of your usage scenario and the expected type of database.'
    )


class AddResourceSchema(BaseModel):
    """Add a resource node to the workflow."""

    resource_type: str = Field(description='Resource node type')
    input_edges: list[BuildEdge] = Field(default_factory=list, description='Input edge connection list for this node')
    arguments: Optional[dict[str, Any]] = Field(
        default=None,
        description='Parameters of the resource node. Not all resource nodes need parameters; depends on user instructions.',
    )


VALID_OPERATES: dict[str, type[BaseModel] | None] = {
    'view_marks': None,
    'search_db': SearchDbSchema,
    'create_db': CreateDbSchema,
    'add': AddResourceSchema,
}

HELP_MESSAGE = 'Specify the action to inspect, e.g.: resource_node_manager(action="help", params={"action": "add"}).'


@tool(parse_docstring=True)
async def resource_node_manager(action: str, params: dict[str, Any], runtime: ToolRuntime[ProjectContext]) -> Command:
    """Resource node manager for adding files, databases, and reference genomes to the workflow.

    Common resource types (add directly without a separate view call):
    - `file`: Generic file or directory input (including single-end reads and `proj:`/`sample:` references).
      args: `file_path` | out: `file_path`
    - `sequence`: Paired-end FASTQ reads input (supports `sample:`/`proj:` references).
      args: `r1`, `r2` | out: `r1`, `r2`
    - `db`: Public biological database (call `search_db` or `create_db` first to obtain `db_id`).
      args: `db_id` | out: `file_path`
    - `GRCh38` / `GRCm39`: Human (GENCODE GRCh38) or mouse (GENCODE GRCm39) reference genome and aligner indexes.
      out: `genome_fasta`, `annotation_gff`, `annotation_gtf`, `bowtie2_index`, `bwa_index`, `hisat2_index`, `minimap2_index`, `star_index`
    - `ncbi_genome`: Any-species NCBI RefSeq reference genome and aligner indexes (connect `value_string` upstream first).
      in: `species_name`, `ncbi_tax_id` | out: `genome_fasta`, `annotation_gff`, `annotation_gtf`, `bowtie2_index`, `bwa_index`, `hisat2_index`, `minimap2_index`, `star_index`

    Other specialized resources are documented in their corresponding Skills; load the relevant Skill and call `add` directly.

    Args:
        action: One of view_marks, search_db, create_db, add, or help.
        params: Parameters used in the action.
    """
    match action:
        case 'help':
            return manager_help_command(params, VALID_OPERATES, HELP_MESSAGE, runtime.tool_call_id)

        case 'view_marks':
            return _view_marks(runtime)

        case 'search_db':
            try:
                validate_param = SearchDbSchema.model_validate(params)
            except ValidationError as e:
                return Command(
                    update={
                        'messages': [
                            ToolMessage(
                                content=format_validation_error('search_db', e, SearchDbSchema),
                                tool_call_id=runtime.tool_call_id,
                            )
                        ]
                    }
                )
            return _search_db(validate_param.query, runtime)

        case 'create_db':
            try:
                validate_param = CreateDbSchema.model_validate(params)
            except ValidationError as e:
                return Command(
                    update={
                        'messages': [
                            ToolMessage(
                                content=format_validation_error('create_db', e, CreateDbSchema),
                                tool_call_id=runtime.tool_call_id,
                            )
                        ]
                    }
                )
            return await _create_db(validate_param.name, validate_param.description, validate_param.query, runtime)

        case 'add':
            try:
                validate_param = AddResourceSchema.model_validate(params)
            except ValidationError as e:
                return Command(
                    update={
                        'messages': [
                            ToolMessage(
                                content=format_validation_error('add', e, AddResourceSchema),
                                tool_call_id=runtime.tool_call_id,
                            )
                        ]
                    }
                )
            return _add_resource(
                validate_param.resource_type,
                validate_param.input_edges,
                runtime,
                validate_param.arguments,
            )

        case _:
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=f'Unknown action: "{action}". Check the workflow-builder system prompt for available actions.',
                            tool_call_id=runtime.tool_call_id,
                        )
                    ]
                }
            )


def _view_marks(
    runtime: ToolRuntime[ProjectContext],
) -> Command:
    """Read persisted markers and markers planned by every builder draft."""
    with Session(engine) as session:
        project_marks = project_file_mapping_crud.get_all_by_project(
            session,
            runtime.context.project_id,
        )
        sample_marks = sample_crud.get_files_by_project(
            session,
            runtime.context.project_id,
        )

    drafts = snapshot_active_workflow(runtime.state)
    content = format_marker_registry(project_marks, sample_marks, list(drafts.values()))
    return Command(update={'messages': [ToolMessage(content=content, tool_call_id=runtime.tool_call_id)]})


def _search_db(query: str, runtime: ToolRuntime[ProjectContext]) -> Command:
    with Session(engine) as session:
        exist_dbs = db_crud.get_by_name_fuzzy(session, query, 10, offset=0)

    if exist_dbs:
        db_blocks = []
        for db in exist_dbs:
            lines = [f'### [{db.id}] {db.name}']
            if db.description and db.description.strip():
                lines.append(f'- description: {db.description.strip()}')
            lines.append(f'- path: `{db.path}`')
            if db.size:
                lines.append(f'- size: {db.size}')
            db_blocks.append('\n'.join(lines))
        content = f'## Matching Biological Databases ({len(exist_dbs)})\n\n' + '\n\n'.join(db_blocks)
    else:
        content = f'No biological databases matched "{query}". Try another keyword or use `action="create_db"`.'

    return Command(
        update={
            'messages': [
                ToolMessage(
                    content=content,
                    tool_call_id=runtime.tool_call_id,
                    artifact={'result_count': len(exist_dbs)},
                )
            ]
        }
    )


async def _create_db(name: str, description: str, query: str, runtime: ToolRuntime[ProjectContext]) -> Command:
    from bioflow_ai.llm.agents.workflow_agent.bio_db_creater import build_bio_db_creator

    question_lines = [query.strip()] if query.strip() else []
    question_lines.append(f'- 名称：{name}')
    if description.strip():
        question_lines.append(f'- 数据库描述：{description.strip()}')
    question_text = '\n'.join(question_lines)

    if runtime.context.auto_approve:
        user_response = '搜索并下载数据库'
    else:
        raw = interrupt(
            {
                'kind': 'biodb_acquisition_choice',
                'name': name,
                'description': description,
                'query': query,
            }
        )
        user_response = str(raw or '').strip()

    bio_db_root = await (await AsyncPath(get_settings().persistent.storage.BIO_DB_PATH).expanduser()).resolve()
    session_label = f'{to_safe_path_segment(runtime.tool_call_id or "biodb")}_{to_safe_path_segment(name)}'
    staging_dir = str(bio_db_root / '.staging' / session_label)

    interrupted = False
    try:
        res = await build_bio_db_creator().ainvoke(
            {
                'messages': [
                    AIMessage(content=question_text),
                    HumanMessage(content=user_response),
                ],
                'local_mount_path': '',
                'download_approved': False,
                'planned_description': '',
                'default_image': '',
                'shell_sessions': {},
            },
            context=BioDbCreatorContext(
                user_id=runtime.context.user_id,
                language=runtime.context.language,
                auto_approve=runtime.context.auto_approve,
                save_message=runtime.context.save_message,
                staging_dir=staging_dir,
                session_label=session_label,
            ),
        )
    except GraphBubbleUp:
        interrupted = True
        raise
    except Exception as exc:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=f'Failed to acquire biological database "{name}": {exc}',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )
    finally:
        if not interrupted:
            with suppress(Exception):
                await asyncio.to_thread(remove_containers_by_label, BIODB_SESSION_LABEL_KEY, session_label)
            shutil.rmtree(staging_dir, ignore_errors=True)

    msgs = res.get('messages', [])
    final_msg = str(msgs[-1].content) if msgs else f'Finished processing "{name}".'
    update: dict[str, Any] = {'messages': [ToolMessage(content=final_msg, tool_call_id=runtime.tool_call_id)]}

    if (db_art := latest_tool_artifact(msgs, 'db_id')) is not None:
        db_id = db_art['db_id']
        if isinstance(db_id, int) and not isinstance(db_id, bool):
            update['new_dbs'] = [db_id]

    return Command(update=update)


def _add_resource(
    resource_type: str,
    input_edges: list[BuildEdge],
    runtime: ToolRuntime[ProjectContext],
    arguments: Optional[dict[str, Any]] = None,
) -> Command:
    if resource_type not in RESOURCES:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=f'Error: Unknown resource type: {resource_type}.',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    resource_schema = RESOURCES[resource_type]
    arguments = arguments or {}
    try:
        resource_schema['args'].model_validate(arguments)
    except ValidationError as e:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content=format_validation_error(f'add ({resource_type})', e, resource_schema['args']),
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    exist_nodes: list[BuildNode] = runtime.state.get('exist_nodes', [])
    node_id, next_node_index = allocate_node_id(exist_nodes, runtime.state.get('next_node_index'))

    node_data: dict[str, Any]
    match resource_type:
        case 'ncbi_genome' | 'GRCh38' | 'GRCm39':
            node_data = {'required_index': []}
        case _:
            node_data = arguments

    new_node = BuildNode(
        id=node_id,
        name=resource_schema['name'],
        type='value_string' if resource_type == 'value_string' else f'resource_{resource_type}',
        input_handles=resource_schema['input_handles'],
        output_handles=resource_schema['output_handles'],
        data=node_data,
    )

    input_edges = bind_candidate_edges(node_id, input_edges)

    result = validate_workflow(
        workflow_document(
            runtime.state,
            nodes=[*exist_nodes, new_node],
            edges=[*runtime.state.get('exist_edges', []), *input_edges],
            project_id=runtime.context.project_id,
        )
    )
    if not result.valid:
        return Command(update={'messages': [ToolMessage(content=result.message, tool_call_id=runtime.tool_call_id)]})

    if resource_type == 'db':
        try:
            with Session(engine) as session:
                bio_db = db_service.get_bio_db(session, int(arguments['db_id']))
                new_node = new_node.model_copy(update={'data': {**node_data, 'db_name': bio_db.name}}, deep=True)
        except Exception as error:
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=f'Unable to load biological database: {error}', tool_call_id=runtime.tool_call_id
                        )
                    ]
                }
            )

    return Command(
        update={
            'exist_nodes': [new_node],
            'exist_edges': input_edges,
            'next_node_index': next_node_index,
            'messages': [
                ToolMessage(
                    content=node_formatter(new_node, heading='Added Resource Node'),
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )
