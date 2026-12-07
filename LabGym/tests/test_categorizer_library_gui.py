"""Categorizer Library dialog: Refresh while the dialog is open (real wx.App)."""

import pytest

from LabGym import mywx  # noqa: F401
import wx

from LabGym.tests.test_categorizer_library import (
	ANIMATION_PARAMS,
	PATTERN_PARAMS,
	_make_model,
)


@pytest.fixture(scope='module')
def wx_app():
	app = wx.App(False)
	yield app
	wx.CallAfter(app.ExitMainLoop)
	app.MainLoop()
	del app
	wx.App._instance = None


@pytest.fixture
def frame(wx_app):
	frame = wx.Frame(None)
	yield frame
	frame.Destroy()
	wx.Yield()


def _open_library(frame, models_dir):
	from LabGym.gui_main import CategorizerLibraryDialog

	dlg = CategorizerLibraryDialog(frame, str(models_dir))
	# Shown modeless so the native list view exists, as it does for users.
	dlg.Show()
	wx.Yield()
	return dlg


def _click(button):
	event = wx.CommandEvent(wx.wxEVT_BUTTON, button.GetId())
	event.SetEventObject(button)
	button.GetEventHandler().ProcessEvent(event)
	wx.Yield()


def _rows(dlg):
	return [dlg._dvlc.GetTextValue(i, 1) for i in range(dlg._dvlc.GetItemCount())]


def test_refresh_after_adding_second_model(frame, tmp_path):
	_make_model(tmp_path, 'first', params=PATTERN_PARAMS)
	dlg = _open_library(frame, tmp_path)
	try:
		assert _rows(dlg) == ['first']

		_make_model(tmp_path, 'second', params=ANIMATION_PARAMS)
		_click(dlg._btn_refresh)

		assert _rows(dlg) == ['first', 'second']
		assert [dlg._dvlc.GetTextValue(i, 5) for i in range(2)] == ['Available', 'Available']
	finally:
		dlg.Destroy()


def test_refresh_after_adding_incomplete_model(frame, tmp_path):
	_make_model(tmp_path, 'first', params=PATTERN_PARAMS)
	dlg = _open_library(frame, tmp_path)
	try:
		_make_model(tmp_path, 'second', params=PATTERN_PARAMS, weights=False)
		_click(dlg._btn_refresh)

		assert _rows(dlg) == ['first', 'second']
		assert dlg._dvlc.GetTextValue(1, 5) == 'Incomplete'
	finally:
		dlg.Destroy()


def test_refresh_keeps_selection_and_checks(frame, tmp_path):
	_make_model(tmp_path, 'b', params=PATTERN_PARAMS)
	dlg = _open_library(frame, tmp_path)
	try:
		dlg._dvlc.SelectRow(0)
		dlg._on_selection_changed(None)
		dlg._dvlc.SetToggleValue(True, 0, 0)

		_make_model(tmp_path, 'a', params=PATTERN_PARAMS)  # sorts above 'b'
		_click(dlg._btn_refresh)

		assert _rows(dlg) == ['a', 'b']
		assert dlg._dvlc.GetSelectedRow() == 1
		assert dlg._library.selected_name == 'b'
		assert [dlg._dvlc.GetToggleValue(i, 0) for i in range(2)] == [False, True]
		assert dlg._txt_details.GetValue().startswith('Name: b\n')
	finally:
		dlg.Destroy()


def test_refresh_from_empty_and_back(frame, tmp_path):
	dlg = _open_library(frame, tmp_path)
	try:
		assert _rows(dlg) == []
		assert dlg._lbl_empty.IsShown()

		_make_model(tmp_path, 'only', params=PATTERN_PARAMS)
		_click(dlg._btn_refresh)
		assert _rows(dlg) == ['only']
		assert not dlg._lbl_empty.IsShown()
	finally:
		dlg.Destroy()


def test_list_events_during_rebuild_are_ignored(frame, tmp_path):
	# Some platforms fire selection/value events while rows are being
	# deleted and appended.  Simulate that on every platform: the
	# handlers must not read rows that do not exist yet.
	_make_model(tmp_path, 'first', params=PATTERN_PARAMS)
	dlg = _open_library(frame, tmp_path)
	try:
		real_append = dlg._dvlc.AppendItem
		reads = []
		real_get_toggle = dlg._dvlc.GetToggleValue

		def append_and_fire(values):
			real_append(values)
			dlg._on_selection_changed(None)
			dlg._on_value_changed(None)
			dlg._update_button_states()

		def checked_get_toggle(row, col):
			reads.append(row)
			assert row < dlg._dvlc.GetItemCount(), f'read missing row {row}'
			return real_get_toggle(row, col)

		dlg._dvlc.AppendItem = append_and_fire
		dlg._dvlc.GetToggleValue = checked_get_toggle

		for name in ('second', 'third'):
			_make_model(tmp_path, name, params=PATTERN_PARAMS)
		_click(dlg._btn_refresh)

		assert _rows(dlg) == ['first', 'second', 'third']
		assert reads  # the guarded paths were exercised
	finally:
		dlg.Destroy()
