# Environment Variables

vLLM Ascend uses the following environment variables to configure the system:

For `ASCEND_RT_VISIBLE_DEVICES` and its interaction with `--device-ids`, see
[NPU Device Selection](device_selection.md). The visibility variable is a runtime
setting and remains supported alongside explicit device selection.

Additionally, Ascend uses vLLM's ordinary AOT compilation cache. The upstream
`VLLM_USE_MEGA_AOT_ARTIFACT` option is disabled on Ascend, including when set
to `1`, because Ascend compilation backends do not support its Inductor
artifact format. This prevents startup failures when reusing compilation
caches on newer PyTorch releases. Ordinary AOT caching and ACL Graph modes
remain available; no configuration change is required. Existing Mega AOT
cache entries are bypassed, so the first startup after upgrading may recompile.

**Note:** Some environment variables have been migrated to `--additional-config` options and removed from the runtime. Use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

## Flash encoder handoff tracing

On each host, set `VLLM_ASCEND_HANDOFF_TRACE` before launching the service.
Use `1` for continuous INFO logging. Leave it unset or set it to `0` for
benchmarks. An absolute path enables live switching in that container.
For example, run the following commands inside each P or D container.

```bash
export VLLM_ASCEND_HANDOFF_TRACE=/tmp/p8.trace
# Launch the service with the environment above. From another shell:
touch /tmp/p8.trace     # start tracing
rm -f /tmp/p8.trace     # stop tracing
touch /tmp/p8.trace     # start again
```

Each event checks the local file independently. Toggle between runs with
requests drained. Changing a shell variable after launch cannot update running
workers. The switch only controls extra `P8TRACE` lines. Existing counters
and the handoff policy are unchanged.

For a smoke test, send fresh prompts longer than 256 tokens at low concurrency
and collect just that interval from all ranks. Check the P and D log slices
together with `python tools/check_encoder_handoff.py --expected 4 p.log d.log`
for a four-request run. A pass requires four matched traces through ticket
issuance, READ marker validation and the final L20 merge with the expected row
count. This checks execution only. Use separate tests for numerical accuracy.
Missing logs or valid fallbacks also give an incomplete result.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}
