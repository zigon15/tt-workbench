"""Labels for network measurements."""


def coord(point):
    return f"({point[0]}, {point[1]})"


def rate_text(rate, clock=None):
    if rate is None:
        return "Rate unavailable"
    text = f"{rate:.3g} B/tick"
    if clock:
        text += f" · ~{rate * clock / 1000:.3g} GB/s"
    return text


def link_name(link):
    wrap = " · wrap" if link.wraps else ""
    return f"NoC {link.noc}  {coord(link.start)} → {coord(link.end)}{wrap}"
