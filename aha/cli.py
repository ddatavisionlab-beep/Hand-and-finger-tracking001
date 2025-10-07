import sys
from typing import Optional

import click
from rich.console import Console


console = Console()


@click.group()
def cli() -> None:
    """AHA: Жёсткий проект проверки внимания, жесты + локальный код-агент."""


@cli.group()
def vision() -> None:
    """Команды компьютерного зрения."""


@vision.command("stream")
@click.option("--camera", default=0, show_default=True, help="Индекс камеры")
@click.option("--record", type=click.Path(dir_okay=False, writable=True), default=None, help="CSV для записи признаков")
def vision_stream(camera: int, record: Optional[str]) -> None:
    """Запустить потоковый трекинг руки с оверлеем признаков."""
    try:
        from .vision.hand_tracker import HandTracker
        from .vision.finger_features import FingerFeatureExtractor
        from .vision.visualizer import Visualizer
        from .utils.camera import VideoCaptureContext
    except Exception as exc:  # pragma: no cover
        console.print(f"[red]Импорт модулей зрения не удался: {exc}")
        sys.exit(1)

    extractor = FingerFeatureExtractor()
    tracker = HandTracker()
    visualizer = Visualizer(write_csv_path=record)

    with VideoCaptureContext(camera) as cap:
        for frame_bgr in cap.frames():
            result = tracker.process(frame_bgr)
            frame_vis = visualizer.draw(frame_bgr, result, extractor)
            if visualizer.show(frame_vis):
                break


@cli.group()
def agent() -> None:
    """Локальный код-агент (поиск, правки)."""


@agent.command("search")
@click.option("--query", required=True, help="Строка или regex для поиска")
@click.option("--regex/--no-regex", default=False, show_default=True)
@click.option("--root", default=".", show_default=True, help="Корень проекта")
def agent_search(query: str, regex: bool, root: str) -> None:
    from .agent.core import Agent

    agent = Agent(root_path=root)
    results = agent.search(query=query, use_regex=regex)
    if not results:
        console.print("[yellow]Ничего не найдено")
        return
    for r in results:
        console.print(f"[green]{r.filepath}:{r.line_no}[/] {r.line.strip()}")


@agent.command("edit")
@click.option("--file", "filepath", required=True, type=click.Path(dir_okay=False))
@click.option("--find", required=True)
@click.option("--replace", required=True)
@click.option("--apply/--no-apply", default=False, show_default=True)
def agent_edit(filepath: str, find: str, replace: str, apply: bool) -> None:
    from .agent.core import Agent

    agent = Agent(root_path=".")
    diff = agent.propose_edit(filepath=filepath, find=find, replace=replace)
    console.print("[cyan]Предложенная правка:[/]")
    console.print(diff)
    if apply:
        agent.apply_edit(filepath=filepath, find=find, replace=replace)
        console.print("[green]Изменения применены[/]")


@cli.group()
def tasks() -> None:
    """Задания на внимание."""


@tasks.command("run")
@click.option("--mode", type=click.Choice(["sequence", "mirror", "hold"], case_sensitive=False), default="sequence", show_default=True)
@click.option("--duration", type=int, default=60, show_default=True, help="Длительность в секундах")
@click.option("--camera", type=int, default=0, show_default=True)
def tasks_run(mode: str, duration: int, camera: int) -> None:
    from .tasks.runner import run_task

    run_task(mode=mode, duration_seconds=duration, camera_index=camera)


