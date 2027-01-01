import re
from pathlib import Path
from typing import Annotated, Literal, NotRequired, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator, model_validator

from bioflow_ai.schemas.archive import CompressionFormat, resolve_compression_format
from bioflow_ai.schemas.tools import Handle
from bioflow_ai.services.workflow.branch_semantics import normalize_patterns, validate_conditions

MARK_NAME_MAX_LENGTH = 50
MARK_NAME_PATTERN = re.compile(r'^[a-z][a-z0-9_]*$')


class NodeSchema(TypedDict):
    name: str
    description: NotRequired[str]
    args: type[BaseModel]
    input_handles: list[Handle]
    output_handles: list[Handle]


class SwitchCondition(BaseModel):
    op: Literal['eq', 'ne', 'gt', 'gte', 'lt', 'lte']
    value: str | int | float

    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class SwitchCase(BaseModel):
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    label: str = ''
    description: str = ''
    when: SwitchCondition | None = None
    default: bool = False

    @field_validator('id')
    @classmethod
    def validate_handle(cls, value: str) -> str:
        """Keep built-in output handles reserved."""
        if value in {'workdir', 'log'}:
            msg = 'Reserved switch handle'
            raise ValueError(msg)
        return value


class FileCountRule(BaseModel):
    kind: Literal['file_count']
    patterns: list[str] = Field(min_length=1)

    _patterns = field_validator('patterns')(normalize_patterns)


class ValueRule(BaseModel):
    kind: Literal['value']
    value_type: Literal['number', 'string']


class _SwitchBase(BaseModel):
    cases: list[SwitchCase] = Field(min_length=2)

    @field_validator('cases')
    @classmethod
    def unique_cases(cls, cases: list[SwitchCase]) -> list[SwitchCase]:
        """Require distinct logical output handles."""
        if len({case.id for case in cases}) != len(cases):
            msg = 'Duplicate switch case ID'
            raise ValueError(msg)
        return cases


class RuleSwitchConfig(_SwitchBase):
    mode: Literal['rule']
    rule: FileCountRule | ValueRule = Field(discriminator='kind')

    @model_validator(mode='after')
    def check_conditions(self) -> Self:
        """Validate operands against the observation type."""
        kind = self.rule.value_type if isinstance(self.rule, ValueRule) else 'number'
        validate_conditions([case.model_dump() for case in self.cases], kind)
        return self


class LLMSwitchConfig(_SwitchBase):
    mode: Literal['llm']
    prompt: str = Field(pattern=r'\S')
    model_role: Literal['agent', 'simple'] = 'agent'

    @model_validator(mode='after')
    def check_choices(self) -> Self:
        """AI choices have no rule predicates or default."""
        if any(case.when or case.default for case in self.cases):
            msg = 'LLM cases cannot declare rule predicates or defaults'
            raise ValueError(msg)
        return self


class SwitchSchema(RootModel[Annotated[RuleSwitchConfig | LLMSwitchConfig, Field(discriminator='mode')]]):
    """Single-choice path router."""


class MergeSchema(BaseModel):
    output_kind: Literal['any', 'file', 'directory'] = 'any'


class SimpleSchema(BaseModel):
    pass


# 处理器节点
class FrozenPathSchema(BaseModel):
    path: str = Field(min_length=1)
    sample_name: str


class ArtifactMarkSchema(BaseModel):
    mark_name: str = Field(min_length=1, max_length=MARK_NAME_MAX_LENGTH, pattern=MARK_NAME_PATTERN.pattern)
    description: str


class SampleMarkCollectionSchema(BaseModel):
    mark_name: str = Field(min_length=1, max_length=MARK_NAME_MAX_LENGTH, pattern=MARK_NAME_PATTERN.pattern)


class SelectFileInFolderSchema(BaseModel):
    file_name: str


class ReadFileContentSchema(BaseModel):
    file_name: str

    @field_validator('file_name')
    @classmethod
    def validate_file_name(cls, file_name: str) -> str:
        """Require a relative file name or glob pattern within the upstream folder."""
        file_pattern = Path(file_name)
        if (
            not file_name
            or file_name == '.'
            or file_pattern.is_absolute()
            or '..' in file_pattern.parts
            or '\\' in file_name
        ):
            msg = 'file_name must be a non-empty relative file name or glob pattern without parent traversal'
            raise ValueError(msg)
        return file_name


class JoinPathSchema(BaseModel):
    relative_path: str

    @field_validator('relative_path')
    @classmethod
    def validate_relative_path(cls, relative_path: str) -> str:
        """Require a non-empty relative path that cannot escape its base path."""
        path = Path(relative_path)
        if (
            not relative_path
            or relative_path == '.'
            or path.is_absolute()
            or '..' in path.parts
            or '\\' in relative_path
        ):
            msg = 'relative_path must be a non-empty relative path without parent traversal'
            raise ValueError(msg)
        return relative_path


class MoveFilesToFolderSchema(BaseModel):
    folder_name: str


class RenameFileSchema(BaseModel):
    new_file_name: str

    @field_validator('new_file_name')
    @classmethod
    def validate_new_file_name(cls, new_file_name: str) -> str:
        """Require a plain file name rather than a path."""
        if (
            not new_file_name
            or new_file_name in {'.', '..'}
            or Path(new_file_name).name != new_file_name
            or '\\' in new_file_name
        ):
            msg = 'new_file_name must be a single, non-empty file name'
            raise ValueError(msg)
        return new_file_name


class CompressSchema(BaseModel):
    compressed_file_name: str
    compression_format: CompressionFormat = Field(
        description=(
            'Compression format. Archive formats work with files and directories; '
            'stream formats `.gz`, `.bz2`, and `.xz` only work with regular files.'
        )
    )

    @field_validator('compressed_file_name')
    @classmethod
    def validate_compressed_file_name(cls, compressed_file_name: str) -> str:
        """Validate that the output is a plain file name."""
        if (
            not compressed_file_name
            or compressed_file_name in {'.', '..'}
            or Path(compressed_file_name).name != compressed_file_name
            or '\\' in compressed_file_name
        ):
            msg = 'compressed_file_name must be a single, non-empty file name'
            raise ValueError(msg)

        return compressed_file_name

    @model_validator(mode='after')
    def validate_compression_format(self) -> 'CompressSchema':
        """Require the selected format to match the output file suffix."""
        resolve_compression_format(self.compressed_file_name, self.compression_format)
        return self


class BindParamSchema(BaseModel):
    parameter: str


# 资源节点
class DbResourceSchema(BaseModel):
    db_id: int


class ValueStringResourceSchema(BaseModel):
    value: str = Field(description='Literal text or sample:<key> to read the current sample metadata field.')


class SequenceResourceSchema(BaseModel):
    r1: str
    r2: str


class FileInputSchema(BaseModel):
    file_path: str


class TextFileResourceSchema(BaseModel):
    file_name: str
    content: str

    @field_validator('file_name')
    @classmethod
    def validate_file_name(cls, file_name: str) -> str:
        """Require a plain file name rather than a path."""
        if not file_name or file_name in {'.', '..'} or Path(file_name).name != file_name or '\\' in file_name:
            msg = 'file_name must be a single, non-empty file name'
            raise ValueError(msg)
        return file_name

    @field_validator('content')
    @classmethod
    def validate_content_size(cls, content: str) -> str:
        """Keep inline text resources small enough for workflow definitions."""
        max_bytes = 5 * 1024 * 1024
        if len(content.encode('utf-8')) > max_bytes:
            msg = f'content must not exceed {max_bytes} UTF-8 bytes'
            raise ValueError(msg)
        return content


PROCESSORS: dict[str, NodeSchema] = {
    'switch': {
        'name': 'Switch',
        'args': SwitchSchema,
        'description': 'Route path to one case. Input value and case output handles are dynamic.',
        'input_handles': [Handle(name='path', description='File or directory to route')],
        'output_handles': [],
    },
    'merge': {
        'name': 'Merge',
        'args': MergeSchema,
        'description': 'Forward the only active candidate path.',
        'input_handles': [Handle(name='candidates', description='Mutually exclusive paths')],
        'output_handles': [Handle(name='path', description='Selected path')],
    },
    'project_mark': {
        'name': 'Project Mark',
        'description': 'Registers one project-level workflow output immediately when this node succeeds. Use only in project-level workflows, and only when the output is read by a later workflow (`proj:<mark_name>`) or by downstream script analysis (`data/project_marks/<mark_name>/`). Do not mark intra-workflow intermediates or unconsumed outputs. The mapping is stored with normal project files but tagged as dynamic, and is cleared when its producer workflow reruns.',
        'args': ArtifactMarkSchema,
        'input_handles': [Handle(name='file', description='Project-level file or directory to register')],
        'output_handles': [],
    },
    'sample_mark': {
        'name': 'Sample Mark',
        'description': 'Registers one output for the current sample immediately when this node succeeds and materializes it into the project collection directory (`collections/<mark_name>/<sample_name>/`). Use only in sample-level workflows, and only when the output is read by a later workflow (`sample:<mark_name>` or `sample_mark_collection`) or by downstream script analysis (`data/collections/<mark_name>/<sample_name>/`). Do not mark intra-workflow intermediates or unconsumed outputs.',
        'args': ArtifactMarkSchema,
        'input_handles': [Handle(name='file', description='Current sample file or directory to register')],
        'output_handles': [],
    },
    'bind_param': {
        'name': 'Bind Parameter',
        'description': (
            'This node binds an upstream file, directory, or text value (`value_string` or `read_file_content`) '
            'to a specified CLI parameter name for use by a CODE node. Connect its output to a CODE node '
            '`input_files` handle for files/directories or `input_values` handle for text values.'
        ),
        'args': BindParamSchema,
        'input_handles': [
            Handle(name='file', description='Upstream file, directory, or text value corresponding to the parameter')
        ],
        'output_handles': [
            Handle(
                name='file_with_param', description='Bound input available for CODE node input_files or input_values'
            )
        ],
    },
    'select_file_in_folder': {
        'name': 'Select File in Folder',
        'description': 'This node is used to select a specific file from a folder. Connect the input handle of this node to the output handle representing the folder. Use the `file_name` parameter to specify the name of the file you want to select within the folder. The output handle of this node will provide the path to the selected file.',
        'args': SelectFileInFolderSchema,
        'input_handles': [Handle(name='folder_path', description='Folder path')],
        'output_handles': [Handle(name='file_path', description='Selected file path')],
    },
    'read_file_content': {
        'name': 'Read File Content',
        'description': 'Reads a UTF-8 text file from an upstream folder and exposes its content through a string `value` output. The `file_name` parameter accepts a file name or glob pattern; when multiple files match, the first path in sorted order is used. Files are limited to 5 MiB.',
        'args': ReadFileContentSchema,
        'input_handles': [Handle(name='folder_path', description='Folder path')],
        'output_handles': [Handle(name='value', description='File content as a string value')],
    },
    'join_path': {
        'name': 'Join Path',
        'description': 'Appends `relative_path` to an upstream file or directory path and returns the joined path. This node only constructs the path; it does not require the resulting path to exist.',
        'args': JoinPathSchema,
        'input_handles': [Handle(name='base_path', description='Base file or directory path')],
        'output_handles': [Handle(name='path', description='Joined path')],
    },
    'copy2folder': {
        'name': 'Copy Files to Folder',
        'description': 'This node is used to copy or hardlink multiple files or directories connected to the input handle into one folder (hardlinking regular workflow outputs by default and performing full isolated copies for resource, value, and mark sources). Use the `folder_name` parameter to specify the name of the output folder.',
        'args': MoveFilesToFolderSchema,
        'input_handles': [Handle(name='files', description='Input files or directories')],
        'output_handles': [Handle(name='folder_path', description='Folder path')],
    },
    'collect_mount_dirs': {
        'name': 'Collect Mount Directories',
        'description': 'This node collects multiple upstream tool working directories and outputs a mount-list manifest. The output is intended to be connected to a tool directory input that supports mountlist expansion.',
        'args': SimpleSchema,
        'input_handles': [Handle(name='dirs', description='Tool working directories')],
        'output_handles': [Handle(name='mount_dir_list', description='Mount-list manifest for downstream tool input')],
    },
    'compress': {
        'name': 'Compress',
        'description': 'Compresses one upstream file or directory. Set `compression_format` explicitly and use the matching suffix in `compressed_file_name`. Supported formats are `.zip`, `.tar`, `.tar.gz`, `.tar.bz2`, `.tar.xz`, `.gz`, `.bz2`, and `.xz`. Stream formats `.gz`, `.bz2`, and `.xz` support regular files only; archive formats also support directories.',
        'args': CompressSchema,
        'input_handles': [Handle(name='input_path', description='File or directory to compress')],
        'output_handles': [Handle(name='compressed_path', description='Generated compressed file')],
    },
    'decompress': {
        'name': 'Decompress',
        'description': 'Automatically detects and decompresses gzip, bzip2, xz, ZIP, TAR, and compressed TAR inputs. The output path is a file for stream compression and a directory for archives.',
        'args': SimpleSchema,
        'input_handles': [Handle(name='compressed_path', description='Compressed file or archive')],
        'output_handles': [Handle(name='output_path', description='Decompressed file or extracted directory')],
    },
    'rename_file': {
        'name': 'Rename File',
        'description': 'This node is used to rename a file. Connect the input handle of this node to the output handle representing the file you want to rename. Use the `new_file_name` parameter to specify the new name for the file. The output handle of this node will provide the path to the renamed file.',
        'args': RenameFileSchema,
        'input_handles': [Handle(name='old_file', description='Old file to be renamed')],
        'output_handles': [Handle(name='renamed_file', description='Renamed file')],
    },
    'optional_file': {
        'name': 'Optional File',
        'description': (
            'Adapts an optional Tool output (`is_required=False`) for `copy2folder`, `sample_mark`, or `project_mark`. '
            'Passes the file path through when the file exists, and omits it when absent so downstream copy or mark '
            'nodes ignore it instead of failing.'
        ),
        'args': SimpleSchema,
        'input_handles': [
            Handle(name='file', description='Optional output file or directory from an upstream Tool node')
        ],
        'output_handles': [Handle(name='file_path', description='Existing file path, or omitted when absent')],
    },
}

RESOURCES: dict[str, NodeSchema] = {
    'sequence': {
        'name': 'Pair-end Reads Input',
        'description': 'Loads one paired-end sequencing input as R1 and R2. Each path may be a plain filesystem path or a `sample:<tag>`/`proj:<keyword>` reference. Those references may point to initial or dynamically marked files. Use the general `file` resource for single-end reads and other ordinary files or directories.',
        'args': SequenceResourceSchema,
        'input_handles': [],
        'output_handles': [
            Handle(name='r1', description='r1 Raw sequence data'),
            Handle(name='r2', description='r2 Raw sequence data'),
        ],
    },
    'file': {
        'name': 'File / Directory Input',
        'description': 'Loads any existing file or directory from a plain path or a `sample:<tag>`/`proj:<keyword>` mapping. Mappings may be initial inputs or dynamically registered workflow outputs. Use this general path resource for non-paired inputs such as single-end reads, custom annotations, images, result files, and directories.',
        'args': FileInputSchema,
        'input_handles': [],
        'output_handles': [Handle(name='file_path', description='Resolved file or directory path')],
    },
    'sample_mark_collection': {
        'name': 'Sample Mark Collection',
        'description': (
            'Returns the materialized project collection folder for a single `mark_name`. '
            'The directory layout is `<folder_path>/<sample_name>/<file_or_dir_contents>`, containing one '
            'subdirectory per sample that currently has this mark. Works as a normal folder input for Docker tools, '
            'CODE nodes (via `bind_param`), `select_file_in_folder`, and ForEach subgraphs.'
        ),
        'args': SampleMarkCollectionSchema,
        'input_handles': [],
        'output_handles': [
            Handle(
                name='folder_path',
                description=(
                    'Directory containing one subfolder per marked sample (<sample_name>/<file_or_contents>). '
                    'Can connect directly to Tool, CODE (via bind_param), or folder processor nodes.'
                ),
            ),
        ],
    },
    'text_file': {
        'name': 'Text File',
        'description': 'This node creates a UTF-8 text file from inline content. Use `file_name` for the output file name and `content` for its exact text content. It is intended for small configuration files, sample lists, and other text inputs required by downstream tools.',
        'args': TextFileResourceSchema,
        'input_handles': [],
        'output_handles': [Handle(name='file_path', description='Generated text file path')],
    },
    'db': {
        'name': 'Biological Database',
        'description': 'This node is used to load a specific biological database. Before adding it, use `resource_node_manager` with action="search_db" to find available databases. If no suitable database exists, use action="create_db" to interactively register a local database directory or explore, confirm, and download one, then pass the returned integer `db_id` parameter when adding this node.',
        'args': DbResourceSchema,
        'input_handles': [],
        'output_handles': [Handle(name='file_path', description='db file path')],
    },
    'ncbi_genome': {
        'name': 'NCBI Reference Genome',
        'description': 'This node is used to load a standard reference genome from NCBI RefSeq. It requires a preceding string variable node input to specify the species name or TaxID of the reference genome to be used.',
        'args': SimpleSchema,
        'input_handles': [
            Handle(
                name='species_name',
                description='(Optional) String variable, species name of the reference gene to be used',
            ),
            Handle(
                name='ncbi_tax_id',
                description='(Optional) String variable, String variable, NCBI taxonomy ID of the species of the reference gene to be used',
            ),
        ],
        'output_handles': [
            Handle(name='genome_fasta', description='Gene fasta file of the reference genome'),
            Handle(name='annotation_gff', description='GFF annotation file of the reference genome'),
            Handle(name='annotation_gtf', description='GTF annotation file of the reference genome'),
            Handle(name='bowtie2_index', description='Bowtie2 index of the reference genome'),
            Handle(name='bwa_index', description='BWA index of the reference genome'),
            Handle(name='hisat2_index', description='HISAT2 index of the reference genome'),
            Handle(name='minimap2_index', description='minimap2 index of the reference genome'),
            Handle(name='star_index', description='STAR index of the reference genome'),
        ],
    },
    'GRCh38': {
        'name': 'GRCh38',
        'description': 'This node loads the human reference genome sequence and annotation released by Gencode, based on the GRCh38 assembly.',
        'args': SimpleSchema,
        'input_handles': [],
        'output_handles': [
            Handle(name='genome_fasta', description='Gene fasta file of the reference genome'),
            Handle(name='annotation_gff', description='GFF annotation file of the reference genome'),
            Handle(name='annotation_gtf', description='GTF annotation file of the reference genome'),
            Handle(name='bowtie2_index', description='Bowtie2 index of the reference genome'),
            Handle(name='bwa_index', description='BWA index of the reference genome'),
            Handle(name='hisat2_index', description='HISAT2 index of the reference genome'),
            Handle(name='minimap2_index', description='minimap2 index of the reference genome'),
            Handle(name='star_index', description='STAR index of the reference genome'),
        ],
    },
    'GRCm39': {
        'name': 'GRCm39',
        'description': 'This node is used to loads Gencode mouse reference genome data based on the GRCm39 assembly',
        'args': SimpleSchema,
        'input_handles': [],
        'output_handles': [
            Handle(name='genome_fasta', description='Gene fasta file of the reference genome'),
            Handle(name='annotation_gff', description='GFF annotation file of the reference genome'),
            Handle(name='annotation_gtf', description='GTF annotation file of the reference genome'),
            Handle(name='bowtie2_index', description='Bowtie2 index of the reference genome'),
            Handle(name='bwa_index', description='BWA index of the reference genome'),
            Handle(name='hisat2_index', description='HISAT2 index of the reference genome'),
            Handle(name='minimap2_index', description='minimap2 index of the reference genome'),
            Handle(name='star_index', description='STAR index of the reference genome'),
        ],
    },
    'value_string': {
        'name': 'String Value',
        'description': 'Outputs literal text or reads the current sample metadata when `value` is `sample:<key>`, for example `sample:organism`. Standard optional metadata keys are `organism`, `assay`, `layout`, and `platform`; custom keys work too. Reads metadata at node execution and fails if the sample or field is missing. Connect its `value` output to a text input such as NCBI genome `species_name`. This does not load sample files or project mappings.',
        'args': ValueStringResourceSchema,
        'input_handles': [],
        'output_handles': [Handle(name='value', description='string value')],
    },
}
