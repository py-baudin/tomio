""" Siemens private DICOM headers: CSA header (SV10) and the ASCCONV protocol

    from tomio import siemens
    csa = siemens.read_csa(ds[0x0029, 0x1010].value)    # CSA image header -> {name: value}
    csa["B_value"], csa["DiffusionGradientDirection"]
    series = siemens.read_csa(ds[0x0029, 0x1020].value)  # CSA series header
    prot = siemens.read_ascconv(series["MrPhoenixProtocol"])  # or the raw bytes of (0029, 1020)
    prot["sWipMemBlock.alFree[5]"], prot["sKSpace.lBaseResolution"]

Only bytes/str inputs: no dependency on a DICOM library (with pydicom: `ds[0x0029, 0x1010].value`).
"""
from __future__ import annotations

import re
import struct


class CSAError(ValueError):
    """ invalid or unsupported CSA header """


_INT_VRS = {"IS", "SL", "SS", "UL", "US"}
_FLOAT_VRS = {"DS", "FD", "FL"}


def read_csa(raw: bytes) -> dict:
    """ parse a Siemens CSA header (SV10 format, e.g. DICOM (0029, 1010) image / (0029, 1020) series)

    Returns {element name: value}: a single value when the element's VM is 1 (None if empty), a list
    otherwise; values are int (VR IS, SL, SS, UL, US), float (DS, FD, FL) or str.
    """
    raw = bytes(raw)
    if not raw.startswith(b"SV10"):
        raise CSAError("Unsupported CSA header (not SV10 / CSA2)")
    ntags, = struct.unpack_from("<I", raw, 8)
    if not 0 < ntags <= 1000:
        raise CSAError(f"Invalid number of CSA elements: {ntags}")
    pos = 16
    elements = {}
    for _ in range(ntags):
        try:
            name, vm, vr, _syngodt, nitems, _xx = struct.unpack_from("<64si4s3i", raw, pos)
        except struct.error:
            raise CSAError("Truncated CSA header") from None
        pos += 84
        name = _cstr(name)
        vr = _cstr(vr)
        items = []
        for _ in range(nitems):
            _x0, length, _x2, _x3 = struct.unpack_from("<4i", raw, pos)
            pos += 16
            if pos + length > len(raw):
                raise CSAError(f"Truncated CSA element: {name}")
            items.append(raw[pos:pos + length])
            pos += length + (-length % 4)
        nvalues = vm if vm > 0 else nitems
        values = [_convert(item, vr) for item in items[:nvalues]]
        while values and values[-1] is None:
            values.pop()
        elements[name] = (values[0] if values else None) if vm == 1 else values
    return elements


def _cstr(data: bytes) -> str:
    return data.split(b"\x00", 1)[0].decode("latin-1")


def _convert(item: bytes, vr: str):
    text = _cstr(item).strip()
    if not text:
        return None
    try:
        if vr in _INT_VRS:
            return int(float(text))
        elif vr in _FLOAT_VRS:
            return float(text)
    except ValueError:
        pass
    return text


_RE_QUOTED = re.compile(r'^("+)(.*?)\1(?!")')
_RE_ASCCONV =re.compile(r"### ASCCONV BEGIN[^\n]*###\s*\n(.*?)### ASCCONV END ###", re.DOTALL)


def read_ascconv(data: bytes | str) -> dict:
    """ parse the ASCCONV protocol (MrPhoenixProtocol) of a Siemens series

    data: the text of the protocol, or bytes containing it (e.g. the raw CSA series header (0029, 1020)).
    Returns a flat dict {name: value} with the protocol names, e.g. `sKSpace.lBaseResolution`,
    `sWipMemBlock.alFree[5]`; values are int (decimal or 0x hexadecimal), float or str (quotes removed).
    """
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("latin-1")
    match = _RE_ASCCONV.search(data)
    if match is None:
        raise CSAError("No ASCCONV block found")
    protocol = {}
    for line in match.group(1).splitlines():
        name, sep, value = line.partition("=")
        if not sep or not name.strip():
            continue
        protocol[name.strip()] = _ascconv_value(value.strip())
    return protocol


def _ascconv_value(text: str):
    match = _RE_QUOTED.match(text)  # "text" or ""text""
    if match:
        return match.group(2)
    elif text.startswith('"'):
        return text.strip('"')
    text = text.split("#", 1)[0].strip()  # trailing comment
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text
