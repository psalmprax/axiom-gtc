"""Preserve syndrome decoding, BP convergence and OSD order across ldpc APIs."""
from importlib.metadata import version


def make_decoder(matrix, *, error_channel, max_iter, bp_method, schedule,
                 ms_scaling_factor=1.0, osd_order=None):
    import ldpc

    major = int(version("ldpc").split(".")[0])
    decoder = ldpc.BpDecoder if osd_order is None else ldpc.BpOsdDecoder
    opts = {} if osd_order is None else dict(osd_method="OSD_CS", osd_order=osd_order)
    if major == 2:
        if osd_order is None:
            opts.update(input_vector_type="syndrome", omp_thread_count=1)
        return decoder(matrix, error_channel=error_channel, max_iter=max_iter,
                       bp_method=bp_method, schedule=schedule,
                       ms_scaling_factor=ms_scaling_factor, **opts)
    if major != 3:
        raise RuntimeError(f"Unvalidated ldpc major version {major}")
    rule = {"minimum_sum": "MinSum", "product_sum": "ProductSum"}[bp_method]
    order = {"serial": "SerialVerticalBitwise", "parallel": "Flooding"}[schedule]
    if rule == "MinSum":
        opts["min_sum_normalization"] = ms_scaling_factor
    return decoder(matrix, channel_probs=error_channel, max_iterations=max_iter,
                   check_update=rule, schedule=order, precision="f64", **opts)


def bp_converged(decoder):
    # A successful OSD repair does not imply BP convergence.
    if hasattr(decoder, "bp_converged"):
        return bool(decoder.bp_converged)
    return bool(decoder.converge)
