"""For engines that run in a process of their own: they end when the run that started them is gone, so a stopped or
killed run leaves no model in memory."""
import os
import sys
import threading
import time


def stop_with_parent(every: float = 2.0) -> None:
    """Ends this process once its parent has exited (the parent id changes when the system adopts the orphan)."""
    parent = os.getppid()
    if parent == 1:  # the run was gone before this engine got here: it would never see the id change
        sys.exit("the run that started this engine has ended")

    def watch():
        while os.getppid() == parent:
            time.sleep(every)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
