# Bounded action chunk for a 7-joint arm and gripper. Times are simulation time.
std_msgs/Header header          # stamp = stamp of the observation the chunk was computed from
uint32 episode                  # changes at every environment reset
uint32 sequence                 # strictly increasing within an episode
builtin_interfaces/Time expiry  # no command of this chunk may start at or after this time
float64 step_period             # seconds between consecutive commands
uint32 width                    # values per command: 7 joint targets (rad), 1 gripper opening [0, 1]
float64[] commands              # row-major, length = steps * width
