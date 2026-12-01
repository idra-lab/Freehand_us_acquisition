std_msgs/Header header
int64 clarius_timestamp_ns
float64 fps
uint32 width
uint32 height
int32 bits_per_pixel
int32 image_size
int32 format
int32 overlay
float64 microns_per_pixel
float64 pixel_spacing_mm
# Requested Cast research speedOfSound in m/s; 0 means the preset was left unchanged.
float64 speed_of_sound_m_s
float64 origin_x_microns
float64 origin_y_microns
float64 angle
float64[10] tgc_depth_mm
float64[10] tgc_gain_db
string encoding

# castProbeInfo: the only probe state the Cast API can actually read back.
# There is no castGetParameter, so depth comes from the frame geometry and
# focus / overall gain / preset / extended FOV are not obtainable at all.
# -1 means castProbeInfo had not answered yet when this frame was published.
int32 probe_version
int32 probe_elements
int32 probe_pitch_um
int32 probe_radius_mm
# castProbeInfo documents this as "Center frequency in Hz" but a Clarius HD3
# linear probe reports 10, which cannot be hertz. The unit is not what the
# header claims, so the value is carried through unconverted and named for what
# it is rather than for a unit we cannot confirm.
int32 probe_center_frequency_raw

# Array actually identified by probe feedback. Unknown is not phased.
# Installed CAST exposes SwitchArray but no documented per-frame array identity.
string active_array "unknown"
string active_array_source "unavailable_in_cast"
