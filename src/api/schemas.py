"""Frontend-facing stable DTO schemas (zero coupling to underlying ML models)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ScanRequest(BaseModel):
    target_path: str = Field(..., description="Absolute path to NAS mounted photo directory")
    run_async: bool = Field(default=True, description="Run in background worker thread")


class TagPatchItem(BaseModel):
    tag: str = Field(..., description="One of the 9 business category names (or custom tag)")
    state: Literal["active", "rejected", "auto"] = Field(
        default="active",
        description="'active' locks tag on; 'rejected' permanently suppresses false positive; 'auto' unlocks override",
    )
    note: str = Field(default="manual_user_override")


class TagPatchRequest(BaseModel):
    updates: list[TagPatchItem]


class BatchTagPatchRequest(BaseModel):
    photo_ids: list[str]
    tag: str
    state: Literal["active", "rejected"] = "active"
    note: str = "batch_user_override"


class ReindexRequest(BaseModel):
    target_embedding_model_id: str = Field(
        ..., description="Model ID registered in configs/models.yaml (e.g. siglip2_so400m_fp16)"
    )
    activate_on_complete: bool = Field(default=True)
    run_async: bool = Field(default=True)


class AddFolderRequest(BaseModel):
    path: str
    auto_scan: bool = Field(
        default=False,
        description="False (default): mount & instantly list photos for viewing without AI scanning; True: also launch Pass-1/Pass-2 scan",
    )
    run_async: bool = True


class CancelJobRequest(BaseModel):
    job_id: str | None = Field(default=None, description="Specific job_id to cancel, or None to cancel all active jobs")


class PhotoIdsRequest(BaseModel):
    photo_ids: list[str]
    delete_disk: bool = False


class ReanalyzeStudioRequest(BaseModel):
    photo_ids: list[str] | None = None
    folder_id: int | None = None
    all: bool = False
    run_async: bool = True


class RenamePersonRequest(BaseModel):
    name: str


class MergePersonsRequest(BaseModel):
    target_id: int
    source_ids: list[int]


class RenameLocationRequest(BaseModel):
    name: str


class MergeLocationsRequest(BaseModel):
    target_id: int
    source_ids: list[int]


class AssignPhotoLocationRequest(BaseModel):
    photo_ids: list[str]
    location_name: str | None = Field(
        default=None,
        description="Target location display name; pass empty/null without lat/lon to unlock back to auto GPS/Trip detection",
    )
    lat: float | None = Field(default=None, description="Optional latitude when pinning directly on Map")
    lon: float | None = Field(default=None, description="Optional longitude when pinning directly on Map")


class VLMToggleRequest(BaseModel):
    enabled: bool = Field(..., description="Enable (load/start) or Disable (stop & release unified memory) VLM slow-brain")
    auto_fallback_untagged: bool | None = Field(
        default=None,
        description="Whether new folder scans automatically send untagged photos to VLM (default False: user triggers manually)",
    )


class VLMAnalyzeRequest(BaseModel):
    scope: Literal["untagged", "selected"] = Field(
        default="untagged",
        description="'untagged' analyzes only unclassified photos; 'selected' analyzes user-picked photo_ids",
    )
    photo_ids: list[str] | None = None
    run_async: bool = True


class DuplicateGroupResolutionItem(BaseModel):
    keep_key: str = Field(..., description="Primary item key to keep ('file:<id>' or 'photo:<photo_id>')")
    drop_keys: list[str] = Field(..., description="Redundant item keys in the group to merge/remove")


class ResolveDuplicatesRequest(BaseModel):
    strategy: Literal["smart_merge_trash", "unlink_library_only", "delete_disk_duplicates"] = Field(
        default="smart_merge_trash",
        description="1: merge metadata & move redundant to trash; 2: merge metadata & unlink from library only; 3: merge metadata & delete redundant disk files",
    )
    groups: list[DuplicateGroupResolutionItem]


class TagDTO(BaseModel):
    tag: str
    confidence: float
    source: str
    is_user_override: int = 0


class PhotoSummaryDTO(BaseModel):
    photo_id: str
    width: int | None = None
    height: int | None = None
    taken_at: str | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    trip_id: str | None = None
    file_paths: list[str]
    tags: list[TagDTO]
    thumbnail_url: str


class PaginatedPhotosResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[PhotoSummaryDTO]


class HealthResponse(BaseModel):
    status: str
    schema_version: str
    unified_memory: dict[str, Any]
    tag_counts: dict[str, int]
    models_runtime: dict[str, Any]
    hardware_accel: dict[str, Any] = Field(default_factory=dict)
