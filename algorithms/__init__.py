from typing import Literal, TypedDict


class Detection(TypedDict):
    label: Literal["misused_land"]
    polygon: list[list[float]]
