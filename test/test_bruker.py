import numpy as np
import pytest

from tomio import bruker


# synthetic ParaVision data

def jcamp_value(value):
    """ JCAMP-DX text of a value (as ParaVision writes it) """
    if isinstance(value, str) and value.startswith("<"):
        return f"( 65 )\n{value}"
    elif isinstance(value, (str, int, float)):
        return str(value)
    elif isinstance(value, tuple):
        return "(" + ", ".join(map(str, value)) + ")"
    elif isinstance(value, list) and isinstance(value[0], tuple):
        body = " ".join("(" + ", ".join(map(str, v)) + ")" for v in value)
        return f"( {len(value)} )\n{body}"
    elif isinstance(value, list):  # strings
        return f"( {len(value)}, 65 )\n" + " ".join(f"<{v}>" for v in value)
    array = np.asarray(value)
    return f"( {', '.join(map(str, array.shape))} )\n" + " ".join(map(str, array.ravel()))


def write_jcamp(path, params):
    lines = ["##TITLE=Parameter List", "##JCAMPDX=4.24", "$$ a comment"]
    lines += [f"##${name}={jcamp_value(value)}" for name, value in params.items()]
    lines.append("##END=")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def make_scan(root, number, frames, visu, *, name="scan", method="Bruker:FLASH", word="<i2"):
    """ scan folder with acqp and pdata/1/{2dseq, visu_pars}; frames: (*core, nframes) stored values """
    scan = root / str(number)
    write_jcamp(scan / "acqp", {"ACQ_scan_name": f"<{name} (E{number})>", "ACQ_method": f"<{method}>"})
    pdata = scan / "pdata" / "1"
    pdata.mkdir(parents=True)
    frames = np.asarray(frames)
    frames.astype(word).ravel(order="F").tofile(pdata / "2dseq")
    nframes = frames.shape[-1]
    params = {
        "VisuCoreFrameCount": nframes,
        "VisuCoreDim": frames.ndim - 1,
        "VisuCoreSize": np.array(frames.shape[:-1]),
        "VisuCoreDimDesc": np.array(["spatial"] * (frames.ndim - 1)),
        "VisuCoreWordType": {"i2": "_16BIT_SGN_INT", "i4": "_32BIT_SGN_INT", "f4": "_32BIT_FLOAT"}[word[1:]],
        "VisuCoreByteOrder": "littleEndian" if word[0] == "<" else "bigEndian",
        "VisuCoreFrameThickness": np.array([1.5]),
    }
    params.update(visu)
    write_jcamp(pdata / "visu_pars", params)
    return scan


#
# JCAMP-DX

def test_parse_params():
    text = "\n".join([
        "##TITLE=Parameter List, ParaVision 6.0.1",
        "$$ comment",
        "##$Int=3",
        "##$Float=-1.5e-3",
        "##$Enum=littleEndian",
        "##$String=( 65 )",
        "<Bruker:DtiEpi>",
        "##$Struct=(0, 1)",
        "##$Array=( 2, 3 )",
        "1 2 3 ",
        "4 5.5 6",
        "##$Enums=( 2 )",
        "spatial spatial",
        "##$Strings=( 3, 65 )",
        "<mm> <Dir 2 B ",
        "1008> <>",
        "##$Structs=( 2 )",
        "(5, <FG_SLICE>, <>, 0, 2) (14, <FG_DIFFUSION>, <diffusion>, 2, ",
        "2)",
        "##$Compressed=( 5 )",
        "@3*(0) 1 2",
        "##END=",
        "##$After=1",
    ])
    params = bruker.parse_params(text)
    assert params["TITLE"] == "Parameter List, ParaVision 6.0.1"
    assert params["Int"] == 3 and isinstance(params["Int"], int)
    assert params["Float"] == -1.5e-3
    assert params["Enum"] == "littleEndian"
    assert params["String"] == "Bruker:DtiEpi"
    assert params["Struct"] == (0, 1)
    assert params["Array"].shape == (2, 3)
    assert np.allclose(params["Array"], [[1, 2, 3], [4, 5.5, 6]])
    assert list(params["Enums"]) == ["spatial", "spatial"]
    assert params["Strings"] == ["mm", "Dir 2 B 1008", ""]
    assert params["Structs"] == [(5, "FG_SLICE", "", 0, 2), (14, "FG_DIFFUSION", "diffusion", 2, 2)]
    assert list(params["Compressed"]) == [0, 0, 0, 1, 2]
    assert "After" not in params


def test_read_params(tmp_path):
    write_jcamp(tmp_path / "method", {"PVM_DwBMat": np.arange(18.0).reshape(2, 3, 3), "PVM_DiffPrepMode": "<SpinEcho>"})
    method = bruker.read_params(tmp_path / "method")
    assert method["PVM_DwBMat"].shape == (2, 3, 3)
    assert np.allclose(method["PVM_DwBMat"][1], np.arange(9, 18).reshape(3, 3))
    assert method["PVM_DiffPrepMode"] == "SpinEcho"


#
# images

ORIENT_Z = [1, 0, 0, 0, 1, 0, 0, 0, 1]
ORIENT_SAG = [0, 1, 0, 0, 0, -1, -1, 0, 0]


def test_read_2d_slices_echoes(tmp_path):
    # 4 x 3 frames, 2 echoes (fastest) x 3 slices, decreasing z
    rng = np.random.default_rng(0)
    stored = rng.integers(-100, 100, size=(4, 3, 6))
    slope = np.arange(1, 7) * 0.5
    positions = [[-2, -1.5, 5], [-2, -1.5, 3], [-2, -1.5, 1]]
    scan = make_scan(tmp_path, 9, stored, {
        "VisuCoreExtent": np.array([4.0, 6.0]),
        "VisuCoreOrientation": np.array([ORIENT_Z] * 3),
        "VisuCorePosition": np.array(positions, dtype=float),
        "VisuCoreDataSlope": slope,
        "VisuCoreDataOffs": np.full(6, 10.0),
        "VisuFGOrderDescDim": 2,
        "VisuFGOrderDesc": [(2, "<FG_ECHO>", "<>", 0, 1), (3, "<FG_SLICE>", "<>", 1, 2)],
        "VisuGroupDepVals": [("<VisuAcqEchoTime>", 0), ("<VisuCoreOrientation>", 0), ("<VisuCorePosition>", 0)],
        "VisuAcqEchoTime": np.array([5.0, 10.0]),
    })
    vol = bruker.read(scan)
    assert vol.shape == (4, 3, 3, 2)
    expected = (stored * slope + 10).reshape(4, 3, 2, 3, order="F").transpose(0, 1, 3, 2)
    assert np.allclose(vol, expected)
    assert vol.dtype == float
    assert vol.spacing == (1.0, 2.0, 2.0)
    assert vol.origin == (-2.0, -1.5, 5.0)
    assert vol.transform == ((1, 0, 0), (0, 1, 0), (0, 0, -1))
    assert np.allclose(vol.get_coords([0, 0, 2]), positions[2])
    assert vol.metadata["frame_groups"] == "FG_ECHO:2"

    # same from the pdata folder and the 2dseq file
    assert np.allclose(bruker.read(scan / "pdata" / "1"), vol)
    assert np.allclose(bruker.read(scan / "pdata" / "1" / "2dseq"), vol)

    # frame groups
    groups = bruker.frame_groups(bruker.read_params(scan / "pdata" / "1" / "visu_pars"))
    assert [(g.name, g.size) for g in groups] == [("FG_ECHO", 2), ("FG_SLICE", 3)]
    assert np.allclose(groups[0].params["VisuAcqEchoTime"], [5, 10])
    assert set(groups[1].params) == {"VisuCoreOrientation", "VisuCorePosition"}

    # raw frames
    frames, visu = bruker.read_frames(scan, scale=False)
    assert frames.dtype == np.int16 and np.array_equal(frames, stored)


def test_read_3d_cycles(tmp_path):
    stored = np.arange(2 * 3 * 4 * 2).reshape(2, 3, 4, 2)
    scan = make_scan(tmp_path, 10, stored, {
        "VisuCoreExtent": np.array([2.0, 3.0, 8.0]),
        "VisuCoreOrientation": np.array([ORIENT_SAG]),
        "VisuCorePosition": np.array([[1.0, 2.0, 3.0]]),
        "VisuCoreDataSlope": np.array([1.0, 2.0]),
        "VisuCoreDataOffs": np.zeros(2),
        "VisuFGOrderDescDim": 1,
        "VisuFGOrderDesc": [(2, "<FG_CYCLE>", "<>", 0, 0)],
    }, word=">i4")
    vol = bruker.read(scan, dtype=np.float32)
    assert vol.dtype == np.float32
    assert vol.shape == (2, 3, 4, 2)
    assert np.allclose(vol[..., 1], 2 * stored[..., 1])
    assert vol.spacing == (1.0, 1.0, 2.0)
    assert vol.origin == (1.0, 2.0, 3.0)
    assert vol.transform == ((0, 1, 0), (0, 0, -1), (-1, 0, 0))


def test_read_single_slice(tmp_path):
    scan = make_scan(tmp_path, 28, np.ones((3, 3, 1)), {
        "VisuCoreExtent": np.array([3.0, 3.0]),
        "VisuCoreOrientation": np.array([ORIENT_Z]),
        "VisuCorePosition": np.array([[0.0, 0.0, 1.0]]),
    })
    vol = bruker.read(scan)
    assert vol.shape == (3, 3, 1)
    assert vol.spacing == (1.0, 1.0, 1.5)  # frame thickness
    assert vol.metadata["frame_groups"] == ""


def test_read_stacks(tmp_path):
    # 2 slice packages with different orientations (localizer)
    stored = np.arange(2 * 2 * 4).reshape(2, 2, 4)
    scan = make_scan(tmp_path, 2, stored, {
        "VisuCoreExtent": np.array([2.0, 2.0]),
        "VisuCoreOrientation": np.array([ORIENT_Z, ORIENT_Z, ORIENT_SAG, ORIENT_SAG]),
        "VisuCorePosition": np.array([[0, 0, 0], [0, 0, 3], [5, 0, 0], [3, 0, 0]], dtype=float),
        "VisuCoreDataSlope": np.ones(4),
        "VisuFGOrderDescDim": 1,
        "VisuFGOrderDesc": [(4, "<FG_SLICE>", "<>", 0, 2)],
        "VisuGroupDepVals": [("<VisuCoreOrientation>", 0), ("<VisuCorePosition>", 0)],
        "VisuCoreSlicePacksSlices": [(0, 2), (2, 2)],
    })
    with pytest.raises(bruker.BrukerError, match="read_stacks"):
        bruker.read(scan)
    vols = bruker.read_stacks(scan)
    assert len(vols) == 2
    assert np.array_equal(vols[0], stored[:, :, :2]) and np.array_equal(vols[1], stored[:, :, 2:])
    assert vols[0].spacing[2] == 3.0 and vols[1].spacing[2] == 2.0
    assert vols[1].transform == ((0, 1, 0), (0, 0, -1), (-1, 0, 0))
    assert vols[1].origin == (5.0, 0.0, 0.0)

    # unevenly spaced slices: one volume per slice
    scan = make_scan(tmp_path, 3, stored[..., :3], {
        "VisuCoreExtent": np.array([2.0, 2.0]),
        "VisuCoreOrientation": np.array([ORIENT_Z] * 3),
        "VisuCorePosition": np.array([[0, 0, 0], [0, 0, 1], [0, 0, 3]], dtype=float),
        "VisuFGOrderDesc": [(3, "<FG_SLICE>", "<>", 0, 2)],
        "VisuGroupDepVals": [("<VisuCoreOrientation>", 0), ("<VisuCorePosition>", 0)],
    })
    assert [v.origin[2] for v in bruker.read_stacks(scan)] == [0, 1, 3]


def test_read_complex(tmp_path):
    stored = np.arange(2 * 2 * 4).reshape(2, 2, 4)  # complex (fastest) x 2 slices
    scan = make_scan(tmp_path, 4, stored, {
        "VisuCoreExtent": np.array([2.0, 2.0]),
        "VisuCoreOrientation": np.array([ORIENT_Z] * 2),
        "VisuCorePosition": np.array([[0, 0, 0], [0, 0, 1]], dtype=float),
        "VisuCoreFrameType": np.array(["REAL_IMAGE", "IMAGINARY_IMAGE"]),
        "VisuFGOrderDesc": [(2, "<FG_COMPLEX>", "<>", 0, 0), (2, "<FG_SLICE>", "<>", 0, 2)],
        "VisuGroupDepVals": [("<VisuCoreOrientation>", 0), ("<VisuCorePosition>", 0)],
    })
    vol = bruker.read(scan)
    assert vol.shape == (2, 2, 2) and np.iscomplexobj(vol)
    assert np.allclose(vol[..., 1], stored[..., 2] + 1j * stored[..., 3])


def test_errors(tmp_path):
    # spectroscopy: not an image, frames still readable
    scan = make_scan(tmp_path, 6, np.ones((16, 1)), {"VisuCoreDimDesc": "spectroscopic", "VisuCoreExtent": 10.0})
    with pytest.raises(bruker.BrukerError, match="read_frames"):
        bruker.read(scan)
    frames, visu = bruker.read_frames(scan)
    assert frames.shape == (16, 1)

    # no reconstruction
    (tmp_path / "17" / "pdata" / "1").mkdir(parents=True)
    with pytest.raises(bruker.BrukerError, match="No reconstructed image"):
        bruker.read(tmp_path / "17")

    # wrong 2dseq size
    scan = make_scan(tmp_path, 7, np.ones((4, 4, 2)), {"VisuCoreFrameCount": 3})
    with pytest.raises(bruker.BrukerError, match="2dseq size"):
        bruker.read_frames(scan)


def test_list_scans(tmp_path):
    make_scan(tmp_path, 12, np.ones((2, 2, 1)), {}, name="mrf", method="User:mrf")
    make_scan(tmp_path, 3, np.ones((2, 2, 1)), {}, name="localizer")
    write_jcamp(tmp_path / "17" / "acqp", {"ACQ_scan_name": "<cest (E17)>", "ACQ_method": "<User:cest>"})
    (tmp_path / "AdjResult").mkdir()
    scans = bruker.list_scans(tmp_path)
    assert [s["number"] for s in scans] == [3, 12, 17]
    assert [s["name"] for s in scans] == ["localizer", "mrf", "cest"]
    assert scans[1]["method"] == "User:mrf"
    assert [s["recos"] for s in scans] == [[1], [1], []]
    assert scans[0]["path"] == tmp_path / "3"
