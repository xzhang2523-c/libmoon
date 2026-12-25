Contours of aggregation functions
=================================

Each blue line joins pairs of losses with the same scalar score. The
orange dot marks the coordinates of the fixed input vector ``(0.7, 0.3)``.
Follow a contour to see how an increase in one loss can be offset by a
decrease in the other. Each panel uses its own score range.

.. figure:: contours.svg
   :width: 100%
   :alt: Nine score contours. LS has straight lines, Tche and mTche have opposite corner ratios, and their smooth versions have rounded corners.

   The two axes are minimized. The dot locates the input weights and
   carries no information about a solution's optimality.

Reading the geometry
--------------------

* **LS** has a constant exchange rate. A unit decrease in objective 1
  offsets an increase of about 2.33 in objective 2.
* **Tche** changes its active objective at equality of the two weighted
  losses. **mTche** uses reciprocal weights, moving the corner.
* **STche** and **SmTche** replace the sharp maximum with a smooth one.
  **AASF** adds a weighted sum to the smooth reciprocal form.
* **PNorm** measures a weighted norm. **PBI** combines projection and
  perpendicular distance. **COSMOS** includes an angular term, which
  requires a nonzero loss vector.

Reproduce the figure
--------------------

Run :download:`plot_contours.py <plot_contours.py>` with the installed
library. It calls ``get_agg_func`` for each panel. To evaluate a point
directly, use

.. code-block:: python

   import numpy as np
   from libmoon.util.constant import get_agg_func

   y = np.array([[2.0, 5.0]])
   w = np.array([[0.8, 0.2]])
   scores = [get_agg_func(k)(y, w)[0] for k in ("LS", "Tche", "mTche")]
   np.testing.assert_allclose(scores, [2.6, 1.6, 25.0])

The additional ``invagg`` rule requires every objective to be strictly
below its upper reference. Its default reference is one, so the grid
boundary would be outside its domain.
