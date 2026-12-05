from pydantic import BaseModel, ConfigDict

from common.utils import generate_field_title


class ServiceModel(BaseModel):
    """Base class for each service's params model."""

    model_config = ConfigDict(field_title_generator=generate_field_title)
