"""Exercise rendering and view lifecycle without requiring an X server."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from camera_processing.map_views import MapViews, depth_colors
from camera_processing.occ_mapping import GRID_COLS, GRID_ROWS, OCCMapping


class MapViewsTest(unittest.TestCase):
    def test_depth_scale_handles_metres_millimetres_and_invalid_pixels(self):
        bridge = Mock()
        bridge.imgmsg_to_cv2.return_value = np.array([[0., np.inf, np.nan, 1., 4.]])
        a = depth_colors(SimpleNamespace(encoding='32FC1'), bridge)
        self.assertFalse(a[0,:3].any())
        self.assertFalse(np.array_equal(a[0,3], a[0,4]))
        bridge.imgmsg_to_cv2.return_value = np.array([[1000,4000]], np.uint16)
        b = depth_colors(SimpleNamespace(encoding='16UC1'), bridge)
        np.testing.assert_array_equal(a[:,3:], b)

    @patch('camera_processing.map_views.subprocess')
    def test_clicks_close_reopen_and_release_subscriptions(self, process):
        popen = process.Popen
        node = Mock()
        viewer = MapViews(node)
        proc = popen.return_value
        proc.poll.return_value = None
        canvas = np.zeros((500,412,3), np.uint8)
        grid = np.full((GRID_ROWS, GRID_COLS), -1, np.int8)
        grid[13:25,27:31] = 100
        viewer.local = SimpleNamespace(info=SimpleNamespace(height=GRID_COLS,width=GRID_ROWS),
                                       data=grid[::-1,::-1].T.ravel())
        def click(x):
            viewer.click(cv2.EVENT_LBUTTONDOWN, x, 18, 0, None)
            return viewer.display(canvas)
        with patch.multiple(cv2, namedWindow=Mock(), resizeWindow=Mock(), imshow=Mock(),
                            destroyWindow=Mock(), getWindowProperty=Mock(return_value=1)):
            self.assertEqual(viewer.display(canvas).shape, (540,412,3))
            node.create_subscription.assert_not_called()
            popen.assert_not_called()
            cv2.imshow.assert_not_called()
            click(50)
            click(150)
            self.assertEqual(set(viewer.subscriptions), {'RGB','Depth'})
            click(250)
            local = next(c.args[1] for c in cv2.imshow.call_args_list
                         if c.args[0]=='Local OCC' and c.args[1].shape[0]>360)
            np.testing.assert_array_equal(local, OCCMapping.render_grid(grid))
            click(350)
            popen.assert_called_once()
            click(350)
            proc.terminate.assert_called_once()
            proc.poll.return_value = 0
            proc.returncode = 0
            click(50)
            self.assertEqual(set(viewer.subscriptions), {'Depth'})
            self.assertIsNone(viewer.cloud)
            cv2.getWindowProperty.return_value = 0
            viewer.display(canvas)
            self.assertFalse(viewer.windows)
            self.assertEqual(node.destroy_subscription.call_count, 2)
            cv2.getWindowProperty.return_value = 1
            click(50)
            self.assertEqual(viewer.windows, {'RGB'})
            viewer.close()
            self.assertEqual(node.destroy_subscription.call_count, 3)
