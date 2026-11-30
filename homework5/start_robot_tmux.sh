#!/usr/bin/env bash
# HW5: start every rover node in one tmux session (run ON THE ROVER).
#
#   bash ~/ros2_ws/src/robotics-projects/homework5/start_robot_tmux.sh
#   tmux attach -t hw5          # if you were not attached automatically
#
# Windows (switch with Ctrl+b then the number):
#   0 camera    camera node with the HW2 calibration (+ foxglove bridge)
#   1 rectify   image_proc: /camera/image_raw -> /camera/image_rect
#   2 apriltag  apriltag_ros with homework5/config/tags_hw5.yaml (IDs 0-12)
#   3 motor     robot_control motor_control
#   4 hw5       hw5_node.py, command TYPED BUT NOT STARTED: press Enter yourself
#   5 check     free shell for ros2 topic hz / echo
# The topic names follow robot_vision/launch and apriltag_ros/launch in this
# repo. If the HW2-HW4 commands in your shell history differ, use those.
set -u
SESSION=hw5
WS="$HOME/ros2_ws"
REPO="$WS/src/robotics-projects"
SRC="source /opt/ros/\${ROS_DISTRO:-jazzy}/setup.bash 2>/dev/null; source $WS/install/setup.bash; cd $REPO"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION  (or tmux kill-session -t $SESSION)"
  exit 1
fi

tmux new-session -d -s "$SESSION" -n camera
tmux send-keys -t "$SESSION:camera" "$SRC" Enter
tmux send-keys -t "$SESSION:camera" \
  "ros2 launch robot_vision_camera robot_vision_camera.launch.py camera_parameter_path:=$REPO/homework2/calibration/camera_intrinsics.yaml" Enter

tmux new-window -t "$SESSION" -n rectify
tmux send-keys -t "$SESSION:rectify" "$SRC; sleep 3" Enter
tmux send-keys -t "$SESSION:rectify" \
  "ros2 run image_proc rectify_node --ros-args -r image:=/camera/image_raw -r camera_info:=/camera/camera_info -r image_rect:=/camera/image_rect" Enter

tmux new-window -t "$SESSION" -n apriltag
tmux send-keys -t "$SESSION:apriltag" "$SRC; sleep 4" Enter
tmux send-keys -t "$SESSION:apriltag" \
  "ros2 run apriltag_ros apriltag_node --ros-args -r image_rect:=/camera/image_rect -r camera_info:=/camera/camera_info --params-file $REPO/homework5/config/tags_hw5.yaml" Enter

tmux new-window -t "$SESSION" -n motor
tmux send-keys -t "$SESSION:motor" "$SRC" Enter
tmux send-keys -t "$SESSION:motor" "ros2 run robot_control motor_control" Enter

tmux new-window -t "$SESSION" -n hw5
tmux send-keys -t "$SESSION:hw5" "$SRC" Enter
tmux send-keys -t "$SESSION:hw5" "python3 homework5/hw5_node.py"      # no Enter: start it yourself

tmux new-window -t "$SESSION" -n check
tmux send-keys -t "$SESSION:check" "$SRC" Enter
tmux send-keys -t "$SESSION:check" "ros2 topic hz /camera/image_rect"  # no Enter

tmux select-window -t "$SESSION:hw5"
if [ -z "${TMUX:-}" ]; then
  tmux attach -t "$SESSION"
fi
