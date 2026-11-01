from pydantic import BaseModel, Field, EmailStr, field_validator, ValidationError
import re


class UserProfile(BaseModel):

    name: str = Field(min_length=1)
    age: int = Field(ge=18, le=100)
    email: EmailStr
    pan: str

    @field_validator("pan")
    @classmethod
    def validate_pan(cls, value):
        if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", value):
            raise ValueError("Invalid PAN format")
        return value


# Valid user data
try:
    user = UserProfile(
        name="Poojitha",
        age=22,
        email="poojitha@gmail.com",
        pan="ABCDE1234F"
    )

    print("Valid User:")
    print(user.model_dump())

except ValidationError as error:
    print(error)


# Invalid user data
try:
    user = UserProfile(
        name="",
        age=15,
        email="poojitha123",
        pan="ABC123"
    )

except ValidationError as error:
    print("\nInvalid User Data:")
    print(error)