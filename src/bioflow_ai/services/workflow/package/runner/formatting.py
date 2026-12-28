"""Command rendering shared by platform tools and exported projects."""

import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class _UnresolvedField:
    name: str
    conversion: str | None = None


class PartialFormatter(string.Formatter):
    """Preserve runtime fields until input paths are available for safe property lookup."""

    def __init__(self, *, input_paths: dict[str, Path | None] | None = None, strict: bool = False) -> None:
        self.input_paths = input_paths
        self.strict = strict

    def get_value(self, key: int | str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Preserve missing variables during preview, or reject them in strict mode."""
        try:
            return super().get_value(key, args, kwargs)
        except (KeyError, IndexError):
            if self.strict:
                raise
            return _UnresolvedField(name=str(key))

    def get_field(self, field_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, str | int]:
        """Resolve only the three supported properties of declared path inputs."""
        if '.' not in field_name and '[' not in field_name:
            return super().get_field(field_name, args, kwargs)
        if self.input_paths is None:
            return _UnresolvedField(name=field_name), field_name

        input_name, _, attribute = field_name.partition('.')
        if attribute not in {'name', 'stem', 'suffix'} or '[' in field_name:
            message = f'Unsupported path property in {{{field_name}}}; use .name, .stem, or .suffix.'
            raise ValueError(message)
        if input_name not in self.input_paths:
            message = f'Unknown INPUT handle in {{{field_name}}}: {input_name!r}.'
            raise ValueError(message)
        path = self.input_paths[input_name]
        if path is None:
            message = f'{{{field_name}}} requires a path INPUT; value: and mountlist: inputs are not supported.'
            raise ValueError(message)
        return {'name': path.name, 'stem': path.stem, 'suffix': path.suffix}[attribute], input_name

    def convert_field(self, value: Any, conversion: str | None) -> Any:
        """Keep conversions attached to unresolved placeholders across formatting stages."""
        if isinstance(value, _UnresolvedField):
            return _UnresolvedField(name=value.name, conversion=conversion)
        return super().convert_field(value, conversion)

    def format_field(self, value: Any, format_spec: str) -> str:
        """Keep the entire unresolved field, including its format specification."""
        if isinstance(value, _UnresolvedField):
            conversion = f'!{value.conversion}' if value.conversion else ''
            specification = f':{format_spec}' if format_spec else ''
            return f'{{{value.name}{conversion}{specification}}}'
        return super().format_field(value, format_spec)


def render_template(
    template: str,
    dynamic: list[dict],
    immutable: str | None,
    modifiable: str | None,
    paths: dict[str, str],
) -> str:
    """Expand options and file templates before resolving the runtime inputs."""
    positional = sorted((p for p in dynamic if p['is_position']), key=lambda p: p['index'])
    optional = [*filter(None, (immutable, modifiable)), *(p['command'] for p in dynamic if not p['is_position'])]
    formatter = PartialFormatter()
    template = formatter.format(
        template,
        position_params=' '.join(p['command'] for p in positional),
        optional_params=' '.join(optional),
    )
    template = formatter.format(
        template,
        **{key: value.removeprefix('value:').removeprefix('passthrough:') for key, value in paths.items()},
    )
    return ' '.join(template.split())
