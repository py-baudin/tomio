""" Bruker ParaVision: parameter files (JCAMP-DX) and reconstructed images (2dseq)

    from tomio import bruker
    scans = bruker.list_scans("path/to/study")          # scan number, name, method, path
    method = bruker.read_params("study/21/method")      # any JCAMP-DX file -> dict
    vol = bruker.read("study/21")                       # 2dseq of pdata/1 -> Volume
    stacks = bruker.read_stacks("study/2")              # several slice packages -> list of Volume
    groups = bruker.frame_groups(bruker.read_params("study/21/pdata/1/visu_pars"))

Images (`read`, `read_stacks`):
- axes: (x, y, z, *frame groups): x, y (and z for 3d scans) are the core dimensions of the frames,
  2d frames of a slice frame group (`FG_SLICE`) are stacked along z, the other frame groups
  (`VisuFGOrderDesc`, e.g. echo, diffusion, cycle) follow in their ParaVision order;
- values: stored values x `VisuCoreDataSlope` + `VisuCoreDataOffs` (per frame), complex values when
  a `FG_COMPLEX` frame group is present (element 0: real, 1: imaginary);
- geometry: world coordinates are LPS, as DICOM (the DICOM export of ParaVision has
  ImagePositionPatient = `VisuCorePosition`, ImageOrientationPatient = `VisuCoreOrientation` rows);
  `VisuCoreTransposition` describes the encoding only and does not change the stored frames.
"""
from __future__ import annotations

import re
import math
import pathlib
import dataclasses
import numpy as np

from . import volume


class BrukerError(ValueError):
    """ invalid or unsupported ParaVision data """


WORD_TYPES = {
    "_8BIT_UNSGN_INT": "u1",
    "_16BIT_SGN_INT": "i2",
    "_32BIT_SGN_INT": "i4",
    "_32BIT_FLOAT": "f4",
}
BYTE_ORDERS = {"littleEndian": "<", "bigEndian": ">"}


#
# JCAMP-DX parameter files

def read_params(filename) -> dict:
    """ read a ParaVision parameter file (JCAMP-DX: method, acqp, visu_pars, reco, ...)

    Keys: parameter names without the `##` / `##$` prefix.
    Values: int, float, str (enums, strings), tuple (structs), numpy arrays (numerical arrays,
    shaped as declared), list of str (string arrays), list of tuples (struct arrays).
    """
    text = pathlib.Path(filename).read_text(encoding="latin-1")
    return parse_params(text)


def parse_params(text: str) -> dict:
    """ parse the text of a JCAMP-DX parameter file (see `read_params`) """
    records = []
    for line in text.splitlines():
        if line.startswith("##"):
            name, _, value = line[2:].partition("=")
            if name == "END":
                break
            records.append((name.lstrip("$"), value, []))
        elif line.startswith("$$") or not records:
            continue  # comment
        else:
            records[-1][2].append(line)
    return {name: _parse_record(value, lines) for name, value, lines in records}


_RE_DIMS = re.compile(r"^\(\s*\d+(\s*,\s*\d+)*\s*\)$")
_RE_RLE = re.compile(r"@(\d+)\*\(([^)]*)\)")


def _parse_record(head, lines):
    head = head.strip()
    if lines and _RE_DIMS.match(head):
        dims = tuple(int(v) for v in head[1:-1].split(","))
        return _parse_array(_join_lines(lines), dims)
    elif lines:
        return _parse_value(_join_lines([head] + lines))
    return _parse_value(head)


def _join_lines(lines):
    """ join wrapped lines: no separator inside a <string>, a space otherwise """
    text, in_string = "", False
    for line in lines:
        if in_string and text.endswith("\\"):
            text = text[:-1]
        text += ("" if in_string or not text else " ") + line
        in_string = (text.count("<") - text.count(">")) > 0
    return text.strip()


def _parse_array(body, dims):
    body = _RE_RLE.sub(lambda m: " ".join([m.group(2)] * int(m.group(1))), body)
    if body.startswith("<"):
        strings = re.findall(r"<([^>]*)>", body)
        if len(dims) == 1 and len(strings) == 1:
            return strings[0]  # dims: string length
        return strings
    elif body.startswith("("):
        return [_parse_struct(group) for group in _split_structs(body)]
    tokens = body.split()
    values = [_parse_number(token) for token in tokens]
    if any(value is None for value in values):
        values = tokens  # enums
    array = np.array(values)
    if array.size == math.prod(dims):
        array = array.reshape(dims)
    return array


def _parse_value(text):
    text = text.strip()
    if text.startswith("<") and text.endswith(">") and text.count("<") == 1:
        return text[1:-1]
    elif text.startswith("("):
        structs = _split_structs(text)
        if len(structs) == 1:
            return _parse_struct(structs[0])
        return [_parse_struct(struct) for struct in structs]
    number = _parse_number(text)
    return text if number is None else number


def _parse_number(token):
    for kind in (int, float):
        try:
            return kind(token)
        except ValueError:
            pass
    return None


def _split_structs(text):
    """ top-level (...) groups of a text (parentheses inside <strings> ignored) """
    groups, depth, in_string, start = [], 0, False, 0
    for i, char in enumerate(text):
        if char == "<":
            in_string = True
        elif char == ">":
            in_string = False
        elif in_string:
            continue
        elif char == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                groups.append(text[start:i])
    return groups


def _parse_struct(text):
    fields, depth, in_string, current = [], 0, False, ""
    for char in text:
        if char == "<":
            in_string = True
        elif char == ">":
            in_string = False
        elif not in_string and char == "(":
            depth += 1
        elif not in_string and char == ")":
            depth -= 1
        elif not in_string and depth == 0 and char == ",":
            fields.append(current)
            current = ""
            continue
        current += char
    fields.append(current)
    return tuple(_parse_value(field) for field in fields)


#
# study and scans

def list_scans(study) -> list[dict]:
    """ scans of a ParaVision study folder, by scan number

    Each scan: dict with keys `number` (int), `name` (`ACQ_scan_name` without the " (E<n>)" suffix),
    `method` (`ACQ_method`), `path`, `recos` (processing numbers with an image: `pdata/<n>/2dseq`).
    """
    study = pathlib.Path(study)
    scans = []
    for path in study.iterdir():
        if not (path.is_dir() and path.name.isdigit() and (path / "acqp").is_file()):
            continue
        acqp = read_params(path / "acqp")
        name = str(acqp.get("ACQ_scan_name", ""))
        name = re.sub(rf"\s*\(E{path.name}\)$", "", name)
        pdata = path / "pdata"
        recos = sorted(int(p.name) for p in pdata.iterdir() if p.name.isdigit() and (p / "2dseq").is_file()) if pdata.is_dir() else []
        scans.append(dict(number=int(path.name), name=name, method=acqp.get("ACQ_method"), path=path, recos=recos))
    return sorted(scans, key=lambda scan: scan["number"])


def get_pdata(path, reco=1) -> pathlib.Path:
    """ processed data folder (pdata/<reco>) from a scan folder, a pdata folder or one of its files """
    path = pathlib.Path(path)
    if path.is_file():
        path = path.parent
    if (path / "pdata").is_dir():
        path = path / "pdata" / str(reco)
    if not path.is_dir():
        raise BrukerError(f"No processed data folder: {path}")
    elif not (path / "2dseq").is_file() or not (path / "visu_pars").is_file():
        raise BrukerError(f"No reconstructed image (2dseq, visu_pars) in: {path}")
    return path


#
# frame groups

@dataclasses.dataclass
class FrameGroup:
    """ frame group of a 2dseq (`VisuFGOrderDesc`)

    name: e.g. FG_SLICE, FG_ECHO, FG_DIFFUSION, FG_CYCLE, FG_MOVIE, FG_COMPLEX
    size: number of elements
    comment: ParaVision's description
    params: dependent parameters (`VisuGroupDepVals`), one value per element
    """
    name: str
    size: int
    comment: str = ""
    params: dict = dataclasses.field(default_factory=dict)


def frame_groups(visu: dict) -> list[FrameGroup]:
    """ frame groups of a visu_pars dict, first one varying fastest in the 2dseq """
    desc = visu.get("VisuFGOrderDesc", [])
    if isinstance(desc, tuple):
        desc = [desc]
    depvals = visu.get("VisuGroupDepVals", [])
    if isinstance(depvals, tuple):
        depvals = [depvals]
    groups = []
    for size, name, comment, start, count in desc:
        params = {}
        for param, first in depvals[start:start + count]:
            if param in visu:
                values = visu[param]
                if isinstance(values, str):
                    values = [values]
                params[param] = values[first:first + size]
        groups.append(FrameGroup(name=name, size=int(size), comment=comment, params=params))
    return groups


def _per_frame(visu, name, groups, nframes):
    """ values of a parameter for each frame: (nframes, ...) array """
    values = np.asarray(visu[name])
    if values.ndim == 0:
        values = values.reshape(1)
    if groups:
        indices = np.unravel_index(np.arange(nframes), [g.size for g in groups], order="F")
        for group, index in zip(groups, indices):
            if name in group.params:
                first = next(int(first) for param, first in _depvals(visu) if param == name)
                return values[first + index]
    if len(values) == nframes:
        return values
    elif len(values) == 1:
        return np.repeat(values, nframes, axis=0)
    raise BrukerError(f"Cannot assign {name} ({len(values)} values) to {nframes} frames")


def _depvals(visu):
    depvals = visu.get("VisuGroupDepVals", [])
    return [depvals] if isinstance(depvals, tuple) else depvals


#
# images

def read_frames(path, reco=1, *, dtype=float, scale=True) -> tuple[np.ndarray, dict]:
    """ frames of a 2dseq: array (*VisuCoreSize, nframes), and the visu_pars dict

    Any frame type (images, spectra). With `scale`: stored values x slope + offset, cast to `dtype`.
    """
    pdata = get_pdata(path, reco)
    visu = read_params(pdata / "visu_pars")
    core = tuple(int(n) for n in np.atleast_1d(visu["VisuCoreSize"]))
    nframes = int(visu.get("VisuCoreFrameCount", 1))
    try:
        word = WORD_TYPES[visu.get("VisuCoreWordType", "_32BIT_SGN_INT")]
        order = BYTE_ORDERS[visu.get("VisuCoreByteOrder", "littleEndian")]
    except KeyError as exc:
        raise BrukerError(f"Unsupported data type: {exc}") from None
    raw = np.fromfile(pdata / "2dseq", dtype=order + word)
    if raw.size != math.prod(core) * nframes:
        raise BrukerError(f"2dseq size ({raw.size}) does not match {core} x {nframes} frames: {pdata}")
    frames = raw.reshape(core + (nframes,), order="F")
    if not scale:
        return frames, visu
    groups = frame_groups(visu)
    if math.prod(g.size for g in groups) != nframes:
        groups = []
    slope = _per_frame(visu, "VisuCoreDataSlope", groups, nframes) if "VisuCoreDataSlope" in visu else np.ones(nframes)
    offset = _per_frame(visu, "VisuCoreDataOffs", groups, nframes) if "VisuCoreDataOffs" in visu else np.zeros(nframes)
    frames = frames.astype(dtype) * np.asarray(slope, dtype=float) + np.asarray(offset, dtype=float)
    return frames.astype(dtype, copy=False), visu


def read(path, reco=1, *, dtype=float) -> volume.Volume:
    """ 2dseq image as a Volume (x, y, z, *frame groups)

    path: scan folder (uses pdata/<reco>), pdata folder or one of its files.
    Raises BrukerError if the frames are not spatial images (e.g. spectra: use `read_frames`), or if
    the slices do not form one regular stack (several orientations or slice packages: use `read_stacks`).
    """
    stacks = read_stacks(path, reco, dtype=dtype)
    if len(stacks) > 1:
        raise BrukerError(f"The slices form {len(stacks)} stacks (orientations / slice packages): use `read_stacks`")
    return stacks[0]


def read_stacks(path, reco=1, *, dtype=float) -> list[volume.Volume]:
    """ 2dseq image as a list of Volumes (x, y, z, *frame groups), one per regular stack of slices

    Slices of the slice frame group are stacked if they have the same orientation and are evenly
    spaced along their normal; otherwise one volume per slice package (`VisuCoreSlicePacksSlices`),
    or per slice.
    """
    frames, visu = read_frames(path, reco, dtype=dtype)
    core = frames.shape[:-1]
    nframes = frames.shape[-1]
    dimdesc = np.atleast_1d(visu.get("VisuCoreDimDesc", ["spatial"] * len(core)))
    if len(core) not in (2, 3) or any(desc != "spatial" for desc in dimdesc):
        raise BrukerError(f"Not a 2d/3d spatial image (VisuCoreDimDesc: {' '.join(dimdesc)}): use `read_frames`")

    groups = frame_groups(visu)
    if math.prod(g.size for g in groups) != nframes:
        if groups:
            raise BrukerError(f"Frame groups {[(g.name, g.size) for g in groups]} do not match {nframes} frames")
        groups = [FrameGroup("FG_FRAME", nframes)] if nframes > 1 else []
    data = frames.reshape(core + tuple(g.size for g in groups), order="F")

    # per-frame geometry, indexed by frame group elements
    sizes = tuple(g.size for g in groups)
    orient = _per_frame(visu, "VisuCoreOrientation", groups, nframes).reshape((nframes, 3, 3))
    position = _per_frame(visu, "VisuCorePosition", groups, nframes).reshape((nframes, 3))
    orient = orient.reshape(sizes + (3, 3), order="F") if sizes else orient.reshape(3, 3)
    position = position.reshape(sizes + (3,), order="F") if sizes else position.reshape(3)

    # complex data
    names = [g.name for g in groups]
    if "FG_COMPLEX" in names:
        axis = names.index("FG_COMPLEX")
        if groups[axis].size != 2:
            raise BrukerError(f"FG_COMPLEX with {groups[axis].size} elements")
        data = np.take(data, 0, axis=len(core) + axis) + 1j * np.take(data, 1, axis=len(core) + axis)
        orient, position = np.take(orient, 0, axis=axis), np.take(position, 0, axis=axis)
        groups.pop(axis)
        names.pop(axis)

    extent = np.atleast_1d(visu["VisuCoreExtent"]).astype(float)
    spacing = list(extent / np.array(core))
    thickness = float(np.atleast_1d(visu.get("VisuCoreFrameThickness", 1.0))[0])

    # slice group: owner of VisuCorePosition
    islice = next((i for i, g in enumerate(groups) if "VisuCorePosition" in g.params), None)
    if len(core) == 3 or islice is None:
        # single stack: geometry must not vary
        if sizes and not (_constant(orient.reshape(-1, 9)) and _constant(position.reshape(-1, 3))):
            raise BrukerError("Geometry varies across frames without a slice frame group")
        orient0, position0 = orient.reshape(-1, 3, 3)[0], position.reshape(-1, 3)[0]
        if len(core) == 2:
            data = data[:, :, None]
            spacing.append(thickness)
        vol = volume.Volume(data, spacing=spacing, origin=position0, transform=orient0)
        vol.metadata = _metadata(visu, groups)
        return [vol]

    # 2d frames + slice group: move slices to axis 2
    data = np.moveaxis(data, 2 + islice, 2)
    slice_orient = np.moveaxis(orient, islice, 0).reshape(groups[islice].size, -1, 3, 3)[:, 0]
    slice_pos = np.moveaxis(position, islice, 0).reshape(groups[islice].size, -1, 3)[:, 0]
    others = [g for i, g in enumerate(groups) if i != islice]

    vols = []
    for index in _stacks(slice_pos, slice_orient, visu):
        o0, p0 = slice_orient[index[0]], slice_pos[index[0]]
        if len(index) > 1:
            step = slice_pos[index[1]] - p0
            dz = float(np.linalg.norm(step))
            direction = step / dz
        else:
            dz, direction = thickness, o0[2]
        vol = volume.Volume(data[:, :, index], spacing=spacing + [dz], origin=p0, transform=[o0[0], o0[1], direction])
        vol.metadata = _metadata(visu, others)
        vols.append(vol)
    return vols


def _constant(values, tol=1e-6):
    return np.allclose(values, values[:1], rtol=0, atol=tol)


def _regular(positions, orientations, tol=1e-4):
    """ same orientation, evenly spaced along the slice normal """
    if not _constant(orientations.reshape(-1, 9)):
        return False
    elif len(positions) == 1:
        return True
    steps = np.diff(positions, axis=0)
    dz = np.linalg.norm(steps[0])
    normal = orientations[0][2]
    return bool(dz > tol and np.allclose(steps, steps[:1], rtol=0, atol=tol)
                and np.linalg.norm(np.cross(steps[0] / dz, normal)) < tol)


def _stacks(positions, orientations, visu):
    """ slice indices of each regular stack """
    nslices = len(positions)
    if _regular(positions, orientations):
        return [list(range(nslices))]
    packs = visu.get("VisuCoreSlicePacksSlices")
    if isinstance(packs, tuple):
        packs = [packs]
    if not packs or sum(int(count) for _, count in packs) != nslices:
        packs = [(i, 1) for i in range(nslices)]
    stacks = []
    for first, count in packs:
        index = list(range(int(first), int(first) + int(count)))
        if _regular(positions[index], orientations[index]):
            stacks.append(index)
        else:
            stacks.extend([i] for i in index)
    return stacks


def _metadata(visu, groups):
    meta = {"frame_groups": ",".join(f"{g.name}:{g.size}" for g in groups)}
    for key in ("VisuExperimentNumber", "VisuSeriesComment", "VisuAcqSequenceName"):
        if key in visu:
            meta[key] = str(visu[key])
    return meta
