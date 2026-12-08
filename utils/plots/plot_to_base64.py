import base64
from io import BytesIO

from matplotlib import pyplot as plt


def plot_to_base64(fig=None, format="png", bbox_inches="tight", dpi=100):
    """Converts the current or specified matplotlib figure to a base64 string.

    Parameters
    ----------
    fig : matplotlib.figure.Figure, optional
        Specific figure to save. If None, saves the current pyplot figure.
    format : str
        Image format (default 'png').
    bbox_inches : str
        Bounding box style (default 'tight').
    dpi : int
        Resolution in dots per inch (default 100).

    Returns
    -------
    str
        Base64-encoded image string.
    """
    buf = BytesIO()
    if fig:
        fig.savefig(buf, format=format, bbox_inches=bbox_inches, dpi=dpi)
        plt.close(fig)
    else:
        plt.savefig(buf, format=format, bbox_inches=bbox_inches, dpi=dpi)
        plt.close()
    return base64.b64encode(buf.getvalue()).decode("utf-8")