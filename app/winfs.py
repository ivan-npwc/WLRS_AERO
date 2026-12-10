# -*- coding: utf-8 -*-
"""
os.replace for Windows computers: the antivirus, OneDrive / a network share, or the viewer reading the
same file at that moment can hold a file open for a split second, and then os.replace fails with
"Access is denied" (PermissionError). replace() tries again for a few seconds before giving up.
"""
import os
import time


def replace(src, dst, tries=40, wait=0.05):
    for i in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait * min(1 + i, 6))     # up to ~10 s in all
