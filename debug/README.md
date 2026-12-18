# Debug workspace

This directory holds diagnostic helpers and generated artifacts that are not
part of the normal Go2 runtime entry points.

```text
debug/
  tools/             calibration, point-cloud capture, and VLM snapshot helpers
  pointcloud_views/  on-demand camera/top-down snapshots (ignored by Git)
  calibration/       calibration reports and overlays (ignored by Git)
  maps/              local sample/debug point-cloud maps (ignored by Git)
```

Normal stack startup, stopping, control, networking, and ROS services remain in
`tools/`. Do not move those runtime entry points here.

The VLM snapshot flow renders the workstation's local five-second point-cloud
window on demand. No rolling renderer runs on Go2 and no image sequence is
written continuously.

Typical commands:

```bash
python3 debug/tools/calibrate_world_alignment.py
python3 debug/tools/calibrate_l1_to_mid360.py
```
