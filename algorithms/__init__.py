from typing import Literal, TypedDict


class Detection(TypedDict):
    label: Literal["surface_parking", "vacant_lot"]
    polygon: list[list[float]]

