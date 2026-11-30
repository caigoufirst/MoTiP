"""Keep zero-area edge grid records for audit; never infer on them."""
import hashlib
import math
from pathlib import Path
from ..v16_3p.cells import make_tile as _original_make_tile

POLICY = 'v16_3t_audit_only_empty_edge_readbox.1'
_INSTALLED = None


def make_grid_tile(row, col, width, height, mx, my):
    # All previously valid tiles use the original implementation, unchanged.
    try:
        return _original_make_tile(row, col, width, height, mx, my)
    except ValueError as error:
        if str(error) != 'nonpositive canonical readbox':
            raise
    if (type(row) is not int or type(col) is not int or row < 0 or col < 0
            or type(width) is not int or type(height) is not int or min(width,height) <= 0
            or not all(math.isfinite(v) and v > 0 for v in (mx,my))):
        raise ValueError('invalid geometry cannot become an empty edge audit tile')
    x,y=col*960,row*960
    vw=min(1024,math.ceil(width*mx/.25)-x); vh=min(1024,math.ceil(height*my/.25)-y)
    if min(vw,vh) <= 0:
        raise ValueError('target grid index outside canonical extent')
    rx,ry=round(x*.25/mx),round(y*.25/my)
    rw=min(max(1,round(vw*.25/mx)),width-rx)
    rh=min(max(1,round(vh*.25/my)),height-ry)
    if (rw < 0 or rh < 0 or not (rw == 0 or rh == 0)
            or not (0 <= rx <= width and 0 <= ry <= height)
            or (rw == 0 and rx != width) or (rh == 0 and ry != height)):
        raise ValueError('only exactly empty clipped WSI-edge boxes may be audit-only')
    return dict(tile_id=f'r{row:05d}_c{col:05d}',row_index=row,column_index=col,
        x0_target_px=x,y0_target_px=y,nominal_x_um=x*.25,nominal_y_um=y*.25,
        valid_width_target_px=vw,valid_height_target_px=vh,resize_width=vw,resize_height=vh,
        read_x0_level0=rx,read_y0_level0=ry,actual_read_width=rw,actual_read_height=rh,
        mpp_x=mx,mpp_y=my,scale_x_um=mx*rw/vw,scale_y_um=my*rh/vh,
        content_offset_x=0,content_offset_y=0,pad_left=0,pad_top=0,pad_right=1024-vw,pad_bottom=1024-vh,
        actual_x0_um=rx*mx,actual_y0_um=ry*my,actual_x1_um=(rx+rw)*mx,actual_y1_um=(ry+rh)*my,
        origin_delta_x_um=rx*mx-x*.25,origin_delta_y_um=ry*my-y*.25,
        nominal_mpp=.25,tile_size=1024,stride=960,overlap=64,read_level=0)


def require_empty_readbox_unselected(tile, count):
    if min(tile['actual_read_width'],tile['actual_read_height']) <= 0:
        if count != 0 or min(tile['actual_read_width'],tile['actual_read_height']) < 0:
            raise ValueError('empty edge readbox has D support; preserve and stop')


def install(expected_sha256, enabled):
    global _INSTALLED
    if type(enabled) is not bool:
        raise ValueError('explicit empty-edge policy required')
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('empty-edge source binding changed')
    if _INSTALLED is not None:
        if _INSTALLED != enabled:
            raise ValueError('empty-edge policy cannot change in a running process')
        return
    if enabled:
        from . import setup_efficient, setup_readbox_boundary
        setup_efficient.freeze_wsi = setup_readbox_boundary.freeze_wsi
    _INSTALLED = enabled
