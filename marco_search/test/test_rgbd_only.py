"""RGBD launch wiring and look-only search regression checks, without ROS or hardware."""
import ast
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from marco_search.state_machine import LISTEN, MOVE, SETTLE, UPDATE, SearchConfig, SearchMachine


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch(monkeypatch):
    def module(name, **attributes):
        obj = ModuleType(name)
        obj.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, obj)

    class Configuration:
        def __init__(self, name):
            self.name = name

        def perform(self, context):
            return context[self.name]

    def action(**kwargs):
        return SimpleNamespace(**kwargs)

    module('ament_index_python')
    module('ament_index_python.packages', PackageNotFoundError=LookupError,
           get_package_share_directory=lambda name: str(ROOT))
    module('launch', LaunchDescription=list)
    module('launch.actions', DeclareLaunchArgument=action, LogInfo=action, OpaqueFunction=action)
    module('launch.substitutions', LaunchConfiguration=Configuration)
    module('launch_ros')
    module('launch_ros.actions', Node=action)
    return runpy.run_path(str(ROOT / 'launch' / 'search_demo.launch.py'))


@pytest.mark.parametrize('sim', ['false', 'true'])
def test_launch_only_starts_rgbd_search_inputs(launch, sim):
    context = {name: default for name, default, _ in launch['ARGS']}
    context.update(sim=sim, camera_python='system', face_python='system')
    nodes = {node.name: node for node in launch['_setup'](context) if hasattr(node, 'name')}
    assert {'person_node', 'face_node', 'belief_node', 'search_manager'} <= nodes.keys()
    assert not {'audio_node', 'radar_publisher', 'thermal_node', 'mic_array_tf', 'radar_mount_tf'} & nodes.keys()
    assert nodes['belief_node'].parameters[-1]['radar_enabled'] is False
    assert nodes['belief_node'].parameters[-1]['thermal_enabled'] is False
    manager = nodes['search_manager'].parameters[-1]
    assert manager['search.call_marco'] is False
    assert manager['search.face_check'] is True
    assert manager['radar_expected'] is False and manager['thermal_expected'] is False
    if sim == 'false':
        assert nodes['speech_node'].executable == 'speech_node'
        assert 'goto_point' in nodes
    else:
        assert nodes['sim_world'].parameters[0]['radar'] is False
        assert nodes['sim_world'].parameters[0]['answer_probability'] == 0.0


@pytest.mark.parametrize('override', ['audio', 'radar', 'thermal', 'any_sound', 'camera'])
def test_launch_rejects_non_rgbd_search(launch, override):
    context = {name: default for name, default, _ in launch['ARGS']}
    context[override] = 'false' if override == 'camera' else 'true'
    with pytest.raises(ValueError, match='rgbd_only'):
        launch['_setup'](context)


def test_search_nodes_do_not_subscribe_to_other_person_sensors():
    for name in ('belief_node.py', 'search_manager.py'):
        tree = ast.parse((ROOT / 'marco_search' / name).read_text(encoding='utf-8'))
        topics = [call.args[1].value for call in ast.walk(tree)
                  if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                  and call.func.attr == 'create_subscription' and isinstance(call.args[1], ast.Constant)]
        assert '/marco/person/detections' in topics
        assert not {'/marco/audio/sound_event', '/radar/targets', '/marco/thermal/detections'} & set(topics)


def test_rgbd_config_keeps_looking_and_driving_without_polo_or_speech():
    params = yaml.safe_load((ROOT / 'config' / 'search_demo.yaml').read_text(encoding='utf-8'))
    cfg = SearchConfig(**params['search_manager']['ros__parameters']['search'])
    assert cfg.call_marco is False
    assert params['belief_node']['ros__parameters']['radar_enabled'] is False
    assert params['belief_node']['ros__parameters']['thermal_enabled'] is False
    goal = SimpleNamespace(x=2.0, y=0.0, mode='explore', reason='test')
    machine = SearchMachine(cfg, lambda pose: (goal, {}))
    machine.command('start', 0.0)
    # Cross the former stop-4 audio fallback: every stop must stay look-only.
    for cycle in range(7):
        t = cycle * 20.0
        assert machine.state == SETTLE
        actions = machine.tick(t + 1.0, (0, 0, 0))
        assert machine.state == LISTEN and not machine.calling
        assert not any(kind == 'say' for kind, _ in actions)
        machine.tick(t + 1.0 + cfg.look_s + 0.01, (0, 0, 0))
        assert machine.state == UPDATE
        machine.on_belief('sense_closed', t + 5.0, t + 5.0)
        machine.tick(t + 5.1, (0, 0, 0))
        assert machine.state == MOVE
        machine.on_goal_status('SENT', [2.0, 0.0], '', t + 5.2)
        machine.on_goal_status('ARRIVED', [2.0, 0.0], '', t + 6.0)
        machine.tick(t + 6.1, (0, 0, 0))


def test_demo_health_accepts_rgbd_without_other_person_sensors():
    script = (ROOT / 'scripts' / 'run_demo.sh').read_text(encoding='utf-8')
    start = script.index("import json, os, sys", script.index('health() {'))
    check = script[start:script.index('\nEOF', start)]
    required = ('tf_map_to_base', 'goto_point_listening', 'cmd_vel_mux_seen',
                'belief_node', 'person_node', 'speech_node', 'face_node')
    health = dict.fromkeys(required, True)
    health['nav2_costmap_age_s'] = 0.5
    env = dict(os.environ, STATE_JSON=json.dumps({'health': health}),
               RADAR='0', THERMAL='0', FACE='1', SIM='0')
    result = subprocess.run([sys.executable, '-c', check, 'quiet'], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    # The RGBD input itself remains required.
    health['person_node'] = False
    env['STATE_JSON'] = json.dumps({'health': health})
    assert subprocess.run([sys.executable, '-c', check, 'quiet'], env=env,
                          capture_output=True).returncode == 1
