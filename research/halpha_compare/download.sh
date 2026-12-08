#!/bin/zsh
# all SHASSA fields: sm (smoothed), fl (continuum-corrected), h3.mn (H-alpha), du.mn (continuum)
H="/data/meteor_work/reference_halpha/SHASSA"; cd "$H"; n=0
for f in $(cat fields.txt); do
  for s in .sm .fl h3.mn du.mn; do
    o="$f$s.fits.gz"; [ -s "$o" ] && continue
    curl -sfL --retry 3 -m 120 -o "$o.part" "https://amundsen.swarthmore.edu/SHASSA/Images/$o" && mv "$o.part" "$o" || echo "FAIL $o"
  done
  n=$((n+1)); (( n % 25 == 0 )) && echo "$n fields $(date +%T)"
done
echo "done $(date)"
