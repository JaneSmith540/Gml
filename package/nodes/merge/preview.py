"""表格预览同时展示需要核对的合并结果。"""

from package.shared.table_preview import preview as table_preview, summary

__all__ = ["preview", "summary"]


def preview(frame, offset=0, limit=25):
    page = table_preview(frame, offset, limit)
    page["warnings"] = list(getattr(frame, "warnings", ()))
    return page
