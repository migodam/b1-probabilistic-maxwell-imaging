#!/usr/bin/env bash
set -eu
for a in "$@"; do
  "$py" -Bu fem/alternate.py --grids "$a" --layouts S2 S1 --stages local full dg
done
