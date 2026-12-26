# Symmetric unimodality and free multiplicative convolution on the circle

Zenodo: [doi:10.5281/zenodo.25614212](https://doi.org/10.5281/zenodo.25614212) (all versions).

Paper and code for "Free multiplicative convolution preserves symmetric unimodality on the unit circle" by Yitzchak Shmalo.

The paper is [`circle_unimodality.pdf`](circle_unimodality.pdf). Its source is `circle_unimodality.tex`, which reads `glyphtounicode.tex` and the plots in `figures/`; run `pdflatex` on it twice.

The proof in the paper does not depend on any computation. The scripts here test some of its statements in floating point and draw its pictures. They are not a proof and not interval arithmetic.

- `code/check_circle.py` tests Proposition 3.1, the inequalities of its proof and Theorem 2.2 at random points, and computes some free products. The random seeds are fixed.
- The scripts `code/fig_*.py` draw the computed plots. Each writes its plots to `figures/` and the computed numbers to `data/`, and stops with an error if the numbers contradict the statement it illustrates.
- `code/common.py` holds the transforms, the subordination solver and the plot settings.

## Running

The scripts need Python 3 with NumPy and Matplotlib. Run them from the `code` folder:

```
cd code
python check_circle.py
python fig_J.py
```

## License

MIT, see `LICENSE`.
