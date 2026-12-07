"""Reset ApprovalTests' per-process duplicate tracking between pytest runs."""

from approvaltests.file_approver import FileApprover
from approvaltests.approvals import set_default_reporter
from approvaltests.reporters.report_quietly import ReportQuietly


def pytest_configure():
    set_default_reporter(ReportQuietly())


def pytest_runtest_setup():
    FileApprover.previous_approved.clear()
