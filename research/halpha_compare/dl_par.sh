#!/bin/zsh
cd "/data/meteor_work/reference_halpha/SHASSA"
cat todo.txt | xargs -P 4 -I{} sh -c 'curl -sfL --retry 3 -m 180 -o "{}.part" "https://amundsen.swarthmore.edu/SHASSA/Images/{}" && mv "{}.part" "{}" || echo "FAIL {}"'
echo "done $(date)"; ls | grep -c "fits.gz$"
