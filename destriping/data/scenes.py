"""Known FINCH scene identities, acquisition metadata and spectral masks."""

# stdlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    """A source in spatial-first order and its expected identity."""

    name: str
    filename: str
    mirror: str | None
    key: str | None
    shape: tuple[int, ...]
    sha256: str
    drive_id: str | None = None
    dtype: str | None = None
    data_sha256: str | None = None

    @property
    def cube_shape(self):
        """Return depth, height and width for a spectral scene."""
        height, width, depth = self.shape
        return depth, height, width


SATELLITE = (
    Scene(
        "pavia_university",
        "PaviaU.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "paviaU",
        (610, 340, 103),
        "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
    ),
    Scene(
        "pavia_university_gt",
        "PaviaU_gt.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "paviaU_gt",
        (610, 340),
        "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
    ),
    Scene(
        "salinas",
        "Salinas_corrected.mat",
        "wefab/Hyperspectral_Image_Dataset",
        "salinas_corrected",
        (512, 217, 204),
        "5ec1c0d22f56d18ecd336f8e35735863c0f160682e04e0c18ef3f89a3334d87d",
    ),
    Scene(
        "botswana",
        "Botswana.mat",
        "danaroth/botswana",
        "Botswana",
        (1476, 256, 145),
        "f1603903c844cdc2980550b0180688e8e1a72d4292595d1120e1dec2a80a91c7",
    ),
)

OFFLINE = {
    "indian_pines": Scene(
        "indian_pines",
        "indian_pine_array.npy",
        None,
        None,
        (145, 145, 200),
        "8f038e4d81569e38ebfc72a15c9984c150de42580ab260be10a13442e912e451",
        "1Ldd0fsuEqF41hEeAV7v2rgixPAYuOtq2",
        "uint16",
        "1500a19fc9102aeb33c821db58fc02d9b0f9342ef90b32ffc15eb001c177d2ca",
    ),
    "pavia_centre": Scene(
        "pavia_centre",
        "Pavia.mat",
        None,
        "pavia",
        (1096, 715, 102),
        "b60341da323fd271cd97dd6d7a69514d385ccd7fdfc5a60c4ff5994b047f152e",
        "17mYJVi9Sxkm6YTn5IupmWHR4TORvHsvQ",
        "uint16",
        "c213b9238a9007956d1cf96f4259561c98bb3e2bd25b3f18789f38cea192a640",
    ),
    "ksc": Scene(
        "ksc",
        "KSC.mat",
        None,
        "KSC",
        (512, 614, 176),
        "b1ad011cfdb65c853e4f9f6108ca4774467d87f90a5c23b74ff3a2984a3b4786",
        "1DK3Y9izeXIEQiDon-4FA4LdZmm7onbbx",
        "uint16",
        "a80e56d86b33965387afc787a551bcc433a32e9724f74fa1c861a066325c5b4b",
    ),
    "cuprite": Scene(
        "cuprite",
        "Cuprite_f970619t01p02_r02_sc03.a.rfl.mat",
        None,
        "X",
        (512, 614, 224),
        "2c9fa8b09a7587e5ae9680ea0cb5763b214e9042c9950cdbadbdfeee6cff5086",
        "1PwxeDDJsCPR8SmP1WHGFE6TzY2beILgM",
        "int16",
        "a44a3142eb2c14c9a0e97a187b978f3ab9a3af6e45c5a120105f0150e8c56c6b",
    ),
}

CUPRITE_BANDS = (*range(3, 104), *range(114, 148), *range(168, 221))
VARIANT_DIGEST = "9dcf1d80b4640c840c8f640f3d8cf232b69ea697726bce4f2cb8bcbc0fbd3f2d"
