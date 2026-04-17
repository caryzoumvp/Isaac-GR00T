source ~/.conda_env.rc && conda activate tt-isaac-gr00t && \
	bash /workspaces/tensix/tt-metal/models/demos/isaac_gr00t/demo/run_full_graph_cpu_gr1.sh \
	--traj-id 0 --step 0 \
	--task-text "pick the pear from the counter and place it in the plate" \
	--dump-system-inputs

