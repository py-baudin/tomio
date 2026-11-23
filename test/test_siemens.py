import struct
import pytest

from tomio import siemens


def make_csa(elements):
    """ SV10 CSA header from [(name, vm, vr, [item strings])] """
    data = b"SV10\x04\x03\x02\x01" + struct.pack("<2I", len(elements), 77)
    for name, vm, vr, items in elements:
        data += struct.pack("<64si4s3i", name.encode(), vm, vr.encode(), 0, len(items), 77)
        for item in items:
            raw = item.encode() + b"\x00" if item else b""
            data += struct.pack("<4i", len(raw), len(raw), 77, len(raw))
            data += raw + b"\x00" * (-len(raw) % 4)
    return data


PROTOCOL = """
### ASCCONV BEGIN object=MrProtDataImpl@MrProtocolData version=51130001 converter=%MEASCONST%/ConverterList/Prot_Converter.txt ###
ulVersion                                = 51130001
tSequenceFileName                        = ""%CustomerSeq%\\aim_ep2d_diff""
tProtocolName                            = "my protocol"
sKSpace.lBaseResolution                  = 128
sKSpace.dPhaseResolution                 = 0.75
sWipMemBlock.alFree[5]                   = 3	# comment
sMds.ucPhaseNav                          = 0x1
### ASCCONV END ###
"""


def test_read_csa():
    raw = make_csa([
        ("B_value", 1, "IS", ["400"]),
        ("DiffusionGradientDirection", 3, "FD", ["-0.7", "0.7", "0.1"]),
        ("ImaPATModeText", 1, "LO", ["p2"]),
        ("ImageType4MF", 0, "CS", ["ORIGINAL", "PRIMARY", "", ""]),
        ("Empty", 1, "DS", [""]),
        ("MrPhoenixProtocol", 1, "UN", [PROTOCOL]),
    ])
    csa = siemens.read_csa(raw)
    assert csa["B_value"] == 400
    assert csa["DiffusionGradientDirection"] == [-0.7, 0.7, 0.1]
    assert csa["ImaPATModeText"] == "p2"
    assert csa["ImageType4MF"] == ["ORIGINAL", "PRIMARY"]
    assert csa["Empty"] is None
    assert siemens.read_ascconv(csa["MrPhoenixProtocol"])["ulVersion"] == 51130001

    with pytest.raises(siemens.CSAError, match="SV10"):
        siemens.read_csa(b"\x01\x00\x00\x00\x4d\x00\x00\x00")
    with pytest.raises(siemens.CSAError, match="Truncated"):
        siemens.read_csa(raw[:200])


def test_read_ascconv():
    prot = siemens.read_ascconv(b"\x00garbage" + PROTOCOL.encode() + b"\x00more")
    assert prot == {
        "ulVersion": 51130001,
        "tSequenceFileName": "%CustomerSeq%\\aim_ep2d_diff",
        "tProtocolName": "my protocol",
        "sKSpace.lBaseResolution": 128,
        "sKSpace.dPhaseResolution": 0.75,
        "sWipMemBlock.alFree[5]": 3,
        "sMds.ucPhaseNav": 1,
    }
    assert siemens.read_ascconv(PROTOCOL) == prot
    with pytest.raises(siemens.CSAError, match="ASCCONV"):
        siemens.read_ascconv("no protocol")
