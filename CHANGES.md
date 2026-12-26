# Latest revision (video and camera)
- New ar_wordsearch/lattice.py: grid size and pose from the printed cell lines.
- letters.py: lower shape weight + second look at similar letters.
- New ar_wordsearch/app.py and __main__.py; run_video.py is now a short launcher.
- The previous run_video.py is kept as tools/run_video_old.py (old diagnostic report).

# Changes in this revision (image pipeline hardening)

grid.py
- order_points(): fixed a mirrored-grid bug when the sheet is rotated near 45 degrees.
- _fit_axis(): vectorized (about 30x faster) + least-squares refinement (no cell drift on big grids).
- Rows and columns are inferred independently (non-square grids such as 10x12 now work).
- Cell lines/frame are removed by gray-level directional opening (_line_mask) before letter analysis,
  and again (inpaint) before cropping cells. Fixes the "half-spacing lattice" false size (27x27, 31x31).
- Letter-like components are filtered by dominant height (noise/line fragments no longer fake a lattice);
  every threshold mask is scored separately and the best one wins.
- Candidate quadrilaterals are scored on a small (<=480 px) warp -> detection 5-9 s -> <1 s.
- New fallback _corners_from_letters(): finds the grid from the letter cluster when the frame is hidden by a hand/pen or missing.

letters.py
- normalize_glyph(): ignores cell borders and neighbours' ink (border-touching components are dropped).
- Matching: NCC on blurred glyphs, mean of hard-threshold and gray-level descriptor, one matrix product for all templates.
- Every cell returns the top-3 candidates (needed by the tolerant search; spec T3).

solver.py
- Tolerant search accepts a mismatch only if the expected letter is among the cell's top-3 candidates and close to the winner.

pipeline.py
- Tries the 4 sheet orientations; chosen by number of words found, then confidence (spec T3).
- New args: process_image(image, words=[...]) to avoid re-reading the file per frame; results include rotation and candidates_grid.

tools/stress_test.py + tools/synth.py: synthetic test generator used for all numbers in the report.

## Update
- States LOCK/READ/LOST stay visible about 1 s; lines are drawn one word at a time.
- A solved sheet is remembered and restored when it returns (R forgets it).
- Non-puzzle grids are ignored; found words are never erased by later readings.

## Update 2
- Unruled grids: detected from the printed frame plus the letter layout.
- Condensed-font templates added (tools/add_condensed_templates.py; Oswald, Roboto Condensed, Liberation Narrow, DejaVu Condensed).
- Bottom panel: searching / FOUND / NOT FOUND for every word.
- Orientation chosen by number of words found.

## Update 3
- The hand is excluded from optical flow; the grid is held while it covers the sheet.
- A pose is only corrected when the letters still match; automatic recovery (also from a one-row slip) with a counter on screen.
- A title/footer line is no longer taken as an extra grid row.

## Update 4
- Hand detection relative to the paper colour (works under blue light); pens/objects detected by comparing with the sheet as read.
- Lines no longer tremble.
