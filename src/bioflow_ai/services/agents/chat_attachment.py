# ruff: noqa: TRY301 - validation errors are converted to recoverable image/tool failures.
"""Prepare image attachments for user messages and filesystem tool results."""

import base64
import io
import math
import re
import warnings
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast
from xml.etree.ElementTree import Element, tostring

from defusedxml import ElementTree
from PIL import Image, ImageOps, UnidentifiedImageError
from resvg_py import svg_to_bytes
from sqlalchemy.orm import Session
from tinycss2 import parse_component_value_list, parse_declaration_list, serialize

from bioflow_ai.infrastructure.object_storage import files as object_storage
from bioflow_ai.models.resource import File
from bioflow_ai.schemas.agent import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_EDGE,
    ImageMessagePart,
)
from bioflow_ai.services.resource.file import store_file_bytes

MAX_SOURCE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {'PNG', 'JPEG', 'WEBP', 'TIFF'}
SVG_SIZE_DEFAULT = 300
SVG_LENGTH = re.compile(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(px|pt|pc|in|cm|mm|q|em|ex|%)?')
SVG_UNITS = {
    'px': 1,
    'pt': 96 / 72,
    'pc': 16,
    'in': 96,
    'cm': 96 / 2.54,
    'mm': 96 / 25.4,
    'q': 96 / 101.6,
    'em': 12,
    'ex': 6,
}
MEDIA_TYPES = {'PNG': 'image/png', 'JPEG': 'image/jpeg', 'WEBP': 'image/webp'}
DATA_URL = re.compile(r'^data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=]+)$')
IMAGE_REFERENCE_URL = re.compile(r'^/agent-sessions/images/([0-9]+)$')


class ImagePreparationError(ValueError):
    """A user-visible image validation or conversion failure."""


def _check_dimensions(width: int, height: int) -> None:
    if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
        message = 'Image exceeds the 40,000,000 pixel limit or has invalid dimensions.'
        raise ImagePreparationError(message)


def _validate_svg_reference(url: str) -> None:
    """Permit internal fragments and bounded raster data, never external resources."""
    if url.startswith('#'):
        return
    match = DATA_URL.fullmatch(url)
    if match is None:
        message = 'SVG external network and filesystem resources are not supported.'
        raise ImagePreparationError(message)
    try:
        data = base64.b64decode(match[2], validate=True)
        if len(data) > MAX_SOURCE_BYTES:
            message = 'Embedded SVG image exceeds the 20 MiB limit.'
            raise ImagePreparationError(message)
        with Image.open(io.BytesIO(data)) as image:
            _check_dimensions(*image.size)
            if MEDIA_TYPES.get(image.format or '') != match[1]:
                message = 'Unsupported embedded SVG image format.'
                raise ImagePreparationError(message)
            image.load()
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        message = 'Invalid embedded SVG image.'
        raise ImagePreparationError(message) from error


def _validate_svg_css(tokens: list[Any]) -> None:
    """Check parsed CSS, including escaped URLs and nested blocks."""
    for token in tokens:
        if token.type == 'at-keyword' and token.lower_value == 'import':
            message = 'SVG external stylesheets are not supported.'
            raise ImagePreparationError(message)
        if token.type == 'url':
            _validate_svg_reference(token.value)
        elif token.type == 'function':
            if token.lower_name == 'url':
                arguments = [part for part in token.arguments if part.type not in {'whitespace', 'comment'}]
                if len(arguments) != 1 or arguments[0].type != 'string':
                    message = 'Invalid SVG CSS resource reference.'
                    raise ImagePreparationError(message)
                _validate_svg_reference(arguments[0].value)
            else:
                _validate_svg_css(token.arguments)
        elif hasattr(token, 'content'):
            _validate_svg_css(token.content)
        elif token.type == 'error':
            message = 'Invalid SVG CSS resource reference.'
            raise ImagePreparationError(message)


def _svg_length(value: str | None, reference: float) -> float:
    """Resolve root viewport lengths at 96 DPI before allocating a render surface."""
    if value is None:
        return reference
    match = SVG_LENGTH.fullmatch(value.strip().lower())
    if match is None:
        message = 'Unsupported SVG viewport dimension.'
        raise ImagePreparationError(message)
    number = float(match[1])
    unit = match[2] or 'px'
    length = number * (reference / 100 if unit == '%' else SVG_UNITS[unit])
    if not math.isfinite(length) or length <= 0:
        message = 'SVG viewport dimensions must be positive and finite.'
        raise ImagePreparationError(message)
    return length


def _svg_dimensions(root: Element) -> tuple[float, float]:
    reference_width = reference_height = float(SVG_SIZE_DEFAULT)
    if view_box := root.get('viewBox'):
        try:
            x, y, reference_width, reference_height = (float(value) for value in re.split(r'[\s,]+', view_box.strip()))
        except ValueError as error:
            message = 'Invalid SVG viewBox.'
            raise ImagePreparationError(message) from error
        if (
            not all(math.isfinite(value) for value in (x, y, reference_width, reference_height))
            or min(reference_width, reference_height) <= 0
        ):
            message = 'Invalid SVG viewBox.'
            raise ImagePreparationError(message)
    dimensions = {key: root.get(key) for key in ('width', 'height')}
    for declaration in parse_declaration_list(root.get('style', '')):
        if declaration.type == 'declaration' and declaration.lower_name in dimensions:
            dimensions[declaration.lower_name] = serialize(declaration.value).strip()
    width = _svg_length(dimensions['width'], reference_width)
    height = _svg_length(dimensions['height'], reference_height)
    _check_dimensions(math.ceil(width), math.ceil(height))
    return width, height


def _render_svg(data: bytes, max_edge: int) -> bytes:
    """Validate SVG resources, then render a bounded PNG with the bundled Rust engine."""
    root = ElementTree.fromstring(data, forbid_dtd=True)
    if root.tag != '{http://www.w3.org/2000/svg}svg':
        message = 'The input is not an SVG image.'
        raise ImagePreparationError(message)
    ids = {element.get('id') for element in root.iter() if element.get('id')}
    for element in root.iter():
        for key, value in element.attrib.items():
            if key == '{http://www.w3.org/XML/1998/namespace}base' and value:
                message = 'SVG external network and filesystem resources are not supported.'
                raise ImagePreparationError(message)
            if key.rsplit('}', 1)[-1] == 'href' and value:
                _validate_svg_reference(value)
                # resvg treats <image href="#..."> as a filesystem path, not an internal element.
                if value.startswith('#') and (element.tag.rsplit('}', 1)[-1] == 'image' or value[1:] not in ids):
                    message = 'SVG image references must use embedded PNG, JPEG or WebP data.'
                    raise ImagePreparationError(message)
            elif key == 'style' or 'url' in value.lower() or '\\' in value:
                tokens = parse_component_value_list(value)
                _validate_svg_css(tokens)
                element.set(key, serialize(tokens))
        if element.tag == '{http://www.w3.org/2000/svg}style':
            tokens = parse_component_value_list(''.join(element.itertext()))
            _validate_svg_css(tokens)
            element.text = serialize(tokens)
    width, height = _svg_dimensions(root)
    scale = min(1.0, max_edge / max(width, height))
    root.set('width', str(width))
    root.set('height', str(height))
    return svg_to_bytes(
        svg_string=tostring(root, encoding='unicode'),
        width=max(1, round(width * scale)),
        height=max(1, round(height * scale)),
        dpi=96,
        font_size=12,
    )


def prepare_image(data: bytes, filename: str = 'image', page: int = 1) -> ImageMessagePart:
    """Decode, orient and resize one selected page, then return a self-contained image."""
    encoded, part = _render_image(data, filename, page, MAX_IMAGE_EDGE)
    part.url = f'data:{part.media_type};base64,{base64.b64encode(encoded).decode("ascii")}'
    return part


def render_image_preview(path: Path, *, max_edge: int) -> tuple[bytes, str]:
    """Render the first page as a bounded raster without building a data URL."""
    with path.open('rb') as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    encoded, part = _render_image(data, path.name, 1, max_edge)
    return encoded, part.media_type


def _render_image(data: bytes, filename: str, page: int, max_edge: int) -> tuple[bytes, ImageMessagePart]:
    if not data or len(data) > MAX_SOURCE_BYTES:
        message = 'Image must be non-empty and no larger than 20 MiB.'
        raise ImagePreparationError(message)
    if page < 1:
        message = 'Image page numbers start at 1.'
        raise ImagePreparationError(message)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            try:
                opened = Image.open(io.BytesIO(data))
                source_format = opened.format
            except UnidentifiedImageError:
                data = _render_svg(data, max_edge)
                opened = Image.open(io.BytesIO(data))
                source_format = 'SVG'
            with opened:
                image = opened
                if source_format not in {*SUPPORTED_FORMATS, 'SVG'}:
                    message = 'Supported image formats are PNG, JPEG, WebP, TIFF and SVG.'
                    raise ImagePreparationError(message)
                page_count = getattr(image, 'n_frames', 1) if source_format == 'TIFF' else 1
                if page > page_count:
                    message = f'Page {page} does not exist; this image has {page_count} page(s).'
                    raise ImagePreparationError(message)
                image.seek(page - 1)
                _check_dimensions(*image.size)
                note = None
                if image.mode in {'I', 'F'} or image.mode.startswith('I;16'):
                    extrema = cast('tuple[float, float]', image.getextrema())
                    low, high = float(extrema[0]), float(extrema[1])
                    image = (
                        image.convert('F')
                        .point(lambda value: (value - low) * 255 / (high - low) if high > low else value * 0)
                        .convert('L')
                    )
                    note = 'High bit depth image normalized to 8-bit display intensity.'
                image = ImageOps.exif_transpose(image)
                image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                image = image.convert('RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB')
                output_format = 'JPEG' if source_format == 'JPEG' else 'PNG'
                buffer = io.BytesIO()
                image.save(buffer, format=output_format, **({'quality': 90} if output_format == 'JPEG' else {}))
                encoded = buffer.getvalue()
                if len(encoded) > MAX_IMAGE_BYTES:
                    message = 'Prepared image exceeds the 5 MiB limit.'
                    raise ImagePreparationError(message)
                media_type = 'image/jpeg' if output_format == 'JPEG' else 'image/png'
                return encoded, ImageMessagePart(
                    url='',
                    media_type=media_type,
                    filename=PurePosixPath(filename.replace('\\', '/')).name[:255] or 'image',
                    width=image.width,
                    height=image.height,
                    source_format=cast('Literal["PNG", "JPEG", "WEBP", "TIFF", "SVG"]', source_format),
                    page=page,
                    page_count=page_count,
                    conversion_note=note,
                )
    except ImagePreparationError:
        raise
    except Exception as error:
        message = 'Unable to decode or render the image.'
        raise ImagePreparationError(message) from error


def image_content(part: ImageMessagePart) -> list[dict]:
    """Create text labels and a separate visual block for model adapters."""
    label = f'Image: {part.filename}; {part.width}x{part.height}; page {part.page}/{part.page_count}.'
    if part.conversion_note:
        label += f' {part.conversion_note}'
    return [{'type': 'text', 'text': label}, {'type': 'image_url', 'image_url': {'url': part.url}}]


def image_placeholder(image: ImageMessagePart) -> str:
    """Generate a compact XML reference to the existing file registry."""
    return f'<Image id="{image_file_id(image)}"/>'


def image_file_id(image: ImageMessagePart) -> int:
    """Resolve the file ID separately from the existing message-part identity."""
    match = IMAGE_REFERENCE_URL.fullmatch(image.url)
    if match is None:
        message = 'Invalid image file reference.'
        raise ImagePreparationError(message)
    return int(match[1])


def image_reference_content(image: ImageMessagePart) -> list[dict]:
    """Keep readable labels and small placeholders in checkpoint message content."""
    return [image_content(image)[0], {'type': 'text', 'text': image_placeholder(image)}]


def save_image(session: Session, image: ImageMessagePart) -> ImageMessagePart:
    """Store a server-prepared inline image once and replace its data URL with a file reference."""
    data = base64.b64decode(image.url.split(',', 1)[1])
    file = store_file_bytes(session, data, image.filename, image.media_type, 'images')
    return image.model_copy(update={'url': f'/agent-sessions/images/{file.id}'})


def upload_image(data: bytes, filename: str = 'image', page: int = 1) -> ImageMessagePart:
    """Prepare an untrusted image and store the normalized snapshot in the file registry."""
    from bioflow_ai.infrastructure.database import engine
    from bioflow_ai.services._transaction import committing

    image = prepare_image(data, filename, page)
    with Session(engine) as session, committing(session):
        return save_image(session, image)


def read_image_file(session: Session, file_id: int) -> tuple[bytes, str]:
    """Read a stored image snapshot by ID along with its media type."""
    file = session.get(File, file_id)
    if file is None:
        message = 'The image snapshot is no longer available.'
        raise ImagePreparationError(message)
    data = object_storage.read_bytes(file.s3_path, MAX_IMAGE_BYTES)
    try:
        with Image.open(io.BytesIO(data)) as image:
            media_type = MEDIA_TYPES.get(image.format or '')
    except UnidentifiedImageError:
        media_type = None
    if media_type is None:
        message = 'The file is not a prepared image snapshot.'
        raise ImagePreparationError(message)
    return data, media_type


def resolve_image(session: Session, image: ImageMessagePart) -> ImageMessagePart:
    """Accept only references to snapshots stored by the prepare endpoint."""
    if session.get(File, image_file_id(image)) is None:
        message = 'The image snapshot is no longer available.'
        raise ImagePreparationError(message)
    return image


def hydrate_image_references(image_ids: list[str]) -> dict[str, dict]:
    """Load each referenced image once per model request, using its actual media type."""
    from bioflow_ai.infrastructure.database import engine

    hydrated = {}
    with Session(engine) as session:
        for image_id in image_ids:
            if image_id in hydrated:
                continue
            data, media_type = read_image_file(session, int(image_id))
            encoded = base64.b64encode(data).decode('ascii')
            hydrated[image_id] = {'type': 'image_url', 'image_url': {'url': f'data:{media_type};base64,{encoded}'}}
    return hydrated
