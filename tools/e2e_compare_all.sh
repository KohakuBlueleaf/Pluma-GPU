#!/bin/bash
# e2e_compare_all.sh HOSTPICS GPUPICS: the pictures of the checks against each other, one line a pair (e2e_compare.py): c (the scope's program, the solve on the device)
# against a (the CPU alone, the merged tree's read_scene), c_rs (read_scene's own frame stages) against c and a, c2 (c again) and cl (the lamp stage) and ch (the one
# command's switches) against c, ch against a. HOSTPICS has SCENE/SCENE_lookup_map_a.*, GPUPICS has TAG/SCENE/picture.* (scope) and TAG/SCENE/SCENE_lookup_map_TAG.* (read_scene).
here=$(cd "$(dirname "$0")/.." && pwd)
h=$1; g=$2
printf 'scene\tcheck\tident_px%%\tident_val%%\tmax8\tpsnr8\trelMSE\tmean_ratio\n'
for s in two_lamps blog_mirror blog_spheres workshop reading_room arcade; do
    a=$h/$s/${s}_lookup_map_a
    one() { # TAG
        if [ -f "$g/$1/$s/picture.ppm" ]; then echo "$g/$1/$s/picture"; else echo "$g/$1/$s/${s}_lookup_map_$1"; fi
    }
    pair() { # LABEL X Y
        [ -n "$2" ] && [ -n "$3" ] && printf '%s\t%s\t%s\n' "$s" "$1" "$(python3 "$here/tools/e2e_compare.py" "$2" "$3" 2>&1 | tail -1)"
    }
    c=$(one c); crs=$(one c_rs); c2=$(one c2); cl=$(one cl); ch=$(one ch)
    pair "c vs a" "$c" "$a"; pair "c_rs vs c" "$crs" "$c"; pair "c_rs vs a" "$crs" "$a"; pair "c2 vs c" "$c2" "$c"; pair "cl vs c" "$cl" "$c"; pair "ch vs c" "$ch" "$c"; pair "ch vs a" "$ch" "$a"
done
