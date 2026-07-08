"""Utilidades partilhadas do pacote."""

from __future__ import annotations

import sys


def ensure_utf8_stdout() -> None:
    """Reconfigura stdout/stderr para UTF-8.

    Em Windows a consola (e sobretudo o output redirecionado) usa cp1252
    por omissão; um `print` com caracteres como `→` rebentaria com
    UnicodeEncodeError. Chamado no arranque de todos os entry points.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
