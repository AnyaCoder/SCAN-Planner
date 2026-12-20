# Go2 常驻服务

Go2 上的共享链路由用户级 systemd 托管，开机自动启动：

```text
go2-l1.service             打开 Go2 原生 L1 点云
go2-livox.service          Mid-360 驱动
go2-fastlio.service        FAST-LIO2
go2-lio-pgo.service        Scan Context 回环检测与位姿图优化
go2-lio-bridge.service     融合 L1 与 Mid-360，发布 /LIO/*
go2-scan.service           共享 SCAN-Planner（manual + Astra mission）
go2-sport-bridge.service   /cmd_vel -> Unitree Sport
go2-wifi-bridge.service    多客户端 Wi-Fi TCP 桥（9000）
```

部署到 Go2：

```bash
scp tools/go2-ros-exec.sh tools/enable_go2_l1.py tools/scan_wifi_bridge.py \
  unitree@192.168.76.1:/home/unitree/SCAN-Planner/tools/
scp systemd/user/*.service unitree@192.168.76.1:/home/unitree/.config/systemd/user/
ssh unitree@192.168.76.1 '
  chmod +x /home/unitree/SCAN-Planner/tools/go2-ros-exec.sh \
           /home/unitree/SCAN-Planner/tools/enable_go2_l1.py
  systemctl --user daemon-reload
  systemctl --user enable --now go2-l1 go2-livox go2-fastlio go2-lio-pgo go2-lio-bridge \
    go2-scan go2-sport-bridge go2-wifi-bridge
'
```

Go2 的相机发送容器同样需要开机常驻：

```bash
ssh unitree@192.168.76.1 \
  'docker update --restart=always insta360-camera-net && docker start insta360-camera-net'
```

常用检查：

```bash
ssh unitree@192.168.76.1 \
  'systemctl --user is-active go2-l1 go2-livox go2-fastlio go2-lio-pgo go2-lio-bridge go2-scan go2-sport-bridge go2-wifi-bridge'
ssh unitree@192.168.76.1 \
  'journalctl --user-unit go2-scan.service --user-unit go2-lio-pgo.service --user-unit go2-fastlio.service --user-unit go2-wifi-bridge.service -f'
```
