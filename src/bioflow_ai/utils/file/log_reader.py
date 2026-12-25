"""Bounded and offset-based UTF-8 log file reading helpers."""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LOG_TAIL_BYTES = 512 * 1024
MAX_LOG_CHUNK_BYTES = 256 * 1024
MAX_LOG_TAIL_BYTES = 4 * 1024 * 1024

_UTF8_CONT_MASK = 0b1100_0000
_UTF8_CONT_VALUE = 0b1000_0000
_UTF8_2BYTE_MASK = 0b1110_0000
_UTF8_2BYTE_VALUE = 0b1100_0000
_UTF8_3BYTE_MASK = 0b1111_0000
_UTF8_3BYTE_VALUE = 0b1110_0000
_UTF8_4BYTE_MASK = 0b1111_1000
_UTF8_4BYTE_VALUE = 0b1111_0000
_UTF8_MAX_TAIL_LEAD_BYTES = 3
_UTF8_MAX_SEQUENCE_BYTES = 4


@dataclass(frozen=True, slots=True)
class LogSlice:
    """Result of reading either a log tail or an incremental byte delta."""

    content: str
    offset: int
    start_offset: int
    total_bytes: int
    truncated: bool


def _expected_utf8_len(lead_byte: int) -> int:
    if (lead_byte & _UTF8_2BYTE_MASK) == _UTF8_2BYTE_VALUE:
        return 2
    if (lead_byte & _UTF8_3BYTE_MASK) == _UTF8_3BYTE_VALUE:
        return 3
    if (lead_byte & _UTF8_4BYTE_MASK) == _UTF8_4BYTE_VALUE:
        return _UTF8_MAX_SEQUENCE_BYTES
    return 0


def _decode_utf8_chunk(raw: bytes, *, trim_trailing_partial: bool) -> tuple[str, int]:
    """Decode a byte chunk and optionally hold back an incomplete trailing UTF-8 sequence."""
    if not raw:
        return '', 0
    end = len(raw)
    if trim_trailing_partial:
        lookback_limit = max(-1, end - _UTF8_MAX_SEQUENCE_BYTES)
        for index in range(end - 1, lookback_limit, -1):
            byte = raw[index]
            if (byte & _UTF8_CONT_MASK) == _UTF8_CONT_VALUE:
                continue
            expected = _expected_utf8_len(byte)
            if expected and (end - index) < expected:
                end = index
            break
    return raw[:end].decode('utf-8', errors='replace'), end


def read_log_delta(path: Path, *, offset: int, max_bytes: int = MAX_LOG_CHUNK_BYTES) -> LogSlice:
    """Read up to ``max_bytes`` starting from ``offset``; resets to 0 if the file shrank."""
    with path.open('rb') as log_file:
        file_size = os.fstat(log_file.fileno()).st_size
        start = 0 if offset < 0 or offset > file_size else offset
        log_file.seek(start)
        raw = log_file.read(max_bytes)
    hit_cap = (start + len(raw)) < file_size
    content, consumed = _decode_utf8_chunk(raw, trim_trailing_partial=hit_cap)
    return LogSlice(
        content=content,
        offset=start + consumed,
        start_offset=start,
        total_bytes=file_size,
        truncated=start > 0,
    )


def read_log_tail(path: Path, *, tail_bytes: int = DEFAULT_LOG_TAIL_BYTES) -> LogSlice:
    """Read up to ``tail_bytes`` from the end of a log file, aligned on a line boundary."""
    with path.open('rb') as log_file:
        file_size = os.fstat(log_file.fileno()).st_size
        if file_size <= tail_bytes:
            raw = log_file.read()
            return LogSlice(
                content=raw.decode('utf-8', errors='replace'),
                offset=len(raw),
                start_offset=0,
                total_bytes=len(raw),
                truncated=False,
            )

        start = file_size - tail_bytes
        log_file.seek(start)
        raw = log_file.read(tail_bytes)

    newline_index = raw.find(b'\n')
    if newline_index != -1 and newline_index + 1 < len(raw):
        raw = raw[newline_index + 1 :]
        start += newline_index + 1
    else:
        # Single long line without newline: skip up to 3 leading UTF-8 continuation bytes.
        skip = 0
        while skip < min(_UTF8_MAX_TAIL_LEAD_BYTES, len(raw)) and (raw[skip] & _UTF8_CONT_MASK) == _UTF8_CONT_VALUE:
            skip += 1
        if skip:
            raw = raw[skip:]
            start += skip

    return LogSlice(
        content=raw.decode('utf-8', errors='replace'),
        offset=start + len(raw),
        start_offset=start,
        total_bytes=file_size,
        truncated=start > 0,
    )
