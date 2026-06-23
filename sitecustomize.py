try:
    import numpy as _np
    import sklearn.metrics as _sk_metrics

    _original_log_loss = _sk_metrics.log_loss

    def _compatible_log_loss(y_true, y_pred, *args, eps=None, **kwargs):
        if eps is not None:
            y_pred = _np.clip(y_pred, eps, 1 - eps)
        return _original_log_loss(y_true, y_pred, *args, **kwargs)

    _sk_metrics.log_loss = _compatible_log_loss
except Exception:
    pass
