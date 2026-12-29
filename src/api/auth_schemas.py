"""Pydantic request/response schemas for multi-user authentication, password recovery, and admin user management."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class InitialSetupRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: str = Field(default="", max_length=64)
    email: str = Field(default="", max_length=128)


class RegisterAccountRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: str = Field(default="", max_length=64)
    email: str = Field(default="", max_length=128)
    apply_note: str = Field(default="", max_length=300)
    invite_code: str = Field(default="", max_length=64)


class LoginRequest(BaseModel):
    username: str
    password: str
    remember_me: bool = True


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str = Field(..., min_length=6, max_length=128)


class RotateRecoveryKeyRequest(BaseModel):
    current_password: str


class UpdateProfileRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=64)
    email: str | None = Field(default=None, max_length=128)


class ForgotByRecoveryKeyRequest(BaseModel):
    username: str
    recovery_key: str
    new_password: str = Field(..., min_length=6, max_length=128)


class ForgotRequestAdminAssistRequest(BaseModel):
    username: str
    request_note: str = Field(default="", max_length=300)


class ForgotSendEmailOtpRequest(BaseModel):
    username: str


class ForgotConfirmCodeRequest(BaseModel):
    username: str
    reset_code: str
    new_password: str = Field(..., min_length=6, max_length=128)


class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: str = Field(default="", max_length=64)
    email: str = Field(default="", max_length=128)
    role: Literal["admin", "user"] = "user"
    allowed_roots: list[str] | None = None
    can_delete_disk: bool = False


class AdminUpdateUserRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=64)
    email: str | None = Field(default=None, max_length=128)
    role: Literal["admin", "user"] | None = None
    status: Literal["pending", "active", "disabled"] | None = None
    allowed_roots: list[str] | None = None
    can_delete_disk: bool | None = None
    reset_password: str | None = None


class AdminCreateInviteRequest(BaseModel):
    max_uses: int = Field(default=1, ge=1, le=500)
    ttl_days: int = Field(default=7, ge=0, le=365)
    note: str = Field(default="", max_length=120)
    default_roots: list[str] | None = None
    can_delete_disk: bool = False


class AdminUpdateAuthSettingsRequest(BaseModel):
    registration_mode: Literal["approval", "invite_code", "open"] | None = None
    session_ttl_days: int | None = Field(default=None, ge=1, le=365)
    allow_user_upload: bool | None = None
    smtp: dict[str, Any] | None = None
