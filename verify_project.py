import runpy,pathlib
runpy.run_path(str(pathlib.Path(__file__).parent/'tools/verify_yolo_system.py'),run_name='__main__')