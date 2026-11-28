import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
import backend.main as main


class ViewerCamerasTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)/'demo/three'
        self.root.joinpath('meta/episodes/chunk-000').mkdir(parents=True)
        self.cameras=['observation.images.left','observation.images.right','observation.images.depth_rgb']
        self.root.joinpath('meta/info.json').write_text(json.dumps({'fps':30,'features':{name:{'dtype':'video','shape':[480,640,3]} for name in self.cameras}}))
        row={'episode_index':0,'length':2,'tasks':['test-only']}
        for cam in self.cameras:
            row.update({f'videos/{cam}/chunk_index':0,f'videos/{cam}/file_index':0,
                        f'videos/{cam}/from_timestamp':0.,f'videos/{cam}/to_timestamp':1.})
            for chunk in [0,1]:
                video=self.root/f'videos/{cam}/chunk-{chunk:03d}/file-000.mp4';video.parent.mkdir(parents=True,exist_ok=True);video.write_bytes(b'test-only')
        row[f'videos/{self.cameras[2]}/to_timestamp']=float('nan')
        pd.DataFrame([row]).to_parquet(self.root/'meta/episodes/chunk-000/file-000.parquet')
        for i in [0,1]:
            folder=self.root/f'data/chunk-{i:03d}';folder.mkdir(parents=True)
            pd.DataFrame([{'episode_index':0,'timestamp':i/30,'observation.state':[i]*14,'action':[i]*14}]).to_parquet(folder/'file-000.parquet')
        self.hub=patch.object(main,'LEROBOT_HOME',Path(self.temp.name));self.hub.start()
        self.cache=patch.object(main,'_VIEW_CACHE',Path(self.temp.name)/'cache');self.cache.start()
        self.client=TestClient(main.app)
    def tearDown(self):self.cache.stop();self.hub.stop();self.temp.cleanup()
    def test_three_cameras_are_independent_when_one_segment_is_missing(self):
        response=self.client.get('/api/dataset/view/episodes',params={'repo_id':'demo/three'})
        self.assertEqual(response.status_code,200,response.text)
        cams=response.json()['episodes'][0]['cameras'];self.assertEqual(len(cams),3)
        self.assertTrue(cams[self.cameras[0]]['available']);self.assertTrue(cams[self.cameras[1]]['available'])
        self.assertFalse(cams[self.cameras[2]]['available'])
    def test_episode_trajectory_includes_both_data_files(self):
        response=self.client.get('/api/dataset/view/episode',params={'repo_id':'demo/three','episode':0})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['frames'],2);self.assertEqual(len(response.json()['action']),2)
    def test_video_must_be_registered_in_this_dataset(self):
        for cam in ['observation.images.unknown','/tmp','../outside']:
            response=self.client.get('/api/dataset/view/video',params={'repo_id':'demo/three','camera':cam})
            self.assertEqual(response.status_code,400)
    def test_video_supports_http_range_for_browser_seeking(self):
        response=self.client.get('/api/dataset/view/video',params={'repo_id':'demo/three','camera':self.cameras[0]},headers={'Range':'bytes=0-3'})
        self.assertEqual(response.status_code,206,response.text)
        self.assertEqual(response.content,b'test')
    def test_clip_cache_distinguishes_chunks_and_time_ranges(self):
        def encode(cmd,**kwargs):Path(cmd[-1]).write_bytes(b'encoded-fixture');return SimpleNamespace(returncode=0,stderr=b'')
        files=[]
        with patch.object(main.subprocess,'run',side_effect=encode) as run:
            for chunk,start,end in [(0,0.,1.),(1,0.,1.),(0,.2,.8)]:
                response=main.api_dataset_view_clip('demo/three',self.cameras[0],chunk,0,start,end,0)
                files.append(str(response.path))
        self.assertEqual(len(set(files)),3);self.assertEqual(run.call_count,3)

    def test_saved_description_is_episode_specific_and_exported_as_training_task(self):
        dataset = self.root
        episode_path = dataset / 'meta/episodes/chunk-000/file-000.parquet'
        episodes = pd.read_parquet(episode_path)
        episodes['data/chunk_index'] = 0
        episodes['data/file_index'] = 0
        episodes.loc[1] = episodes.loc[0]
        episodes.loc[1, 'episode_index'] = 1
        episodes.loc[1, 'length'] = 1
        episodes.to_parquet(episode_path)
        data_path = dataset / 'data/chunk-000/file-000.parquet'
        frames = pd.read_parquet(data_path)
        frames['task_index'] = 0
        frames.loc[1] = frames.loc[0]
        frames.loc[2] = frames.loc[0]
        frames.loc[2, 'episode_index'] = 1
        frames.to_parquet(data_path)
        (dataset / 'data/chunk-001/file-000.parquet').unlink()
        task_path = dataset / 'meta/tasks.parquet'
        pd.DataFrame({'task_index': [0]}, index=['test-only']).to_parquet(task_path)
        original = data_path.read_bytes()
        params = {'repo_id': 'demo/three'}
        before = self.client.get('/api/dataset/view/episodes', params=params).json()['episodes']
        payload = {**params, 'episode': 0, 'token': before[0]['description_token'],
                   'description': ' 把盒子翻面后推到右侧。 '}
        response = self.client.post('/api/dataset/view/episode-description', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        after = self.client.get('/api/dataset/view/episodes', params=params).json()['episodes']
        self.assertEqual(after[0]['tasks'], ['把盒子翻面后推到右侧。'])
        self.assertTrue(after[0]['description_edited'])
        self.assertEqual(after[1]['tasks'], ['test-only'])
        response = self.client.get('/api/dataset/export', params=params)
        self.assertEqual(response.status_code, 200, response.text if response.status_code != 200 else '')
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            def exported(relative):
                return pd.read_parquet(io.BytesIO(archive.read(f'demo_three/{relative}')))
            tasks = exported('meta/tasks.parquet')
            recorded = exported('data/chunk-000/file-000.parquet')
            self.assertEqual(recorded['task_index'].tolist(), [0, 0, 1])
            self.assertEqual(tasks.index[0], '把盒子翻面后推到右侧。')
            self.assertEqual(tasks['task_index'].tolist(), [0, 1])
            self.assertEqual(exported('meta/episodes/chunk-000/file-000.parquet').iloc[0]['tasks'].tolist(),
                             ['把盒子翻面后推到右侧。'])
        self.assertEqual(data_path.read_bytes(), original)
        episodes.loc[0, 'length'] = 3
        episodes.to_parquet(episode_path)
        self.assertEqual(self.client.post('/api/dataset/view/episode-description', json=payload).status_code, 409)
        self.assertEqual(self.client.get('/api/dataset/export', params=params).status_code, 409)

    def test_apply_description_updates_source_dataset_and_keeps_backup(self):
        dataset = self.root
        episode_path = dataset / 'meta/episodes/chunk-000/file-000.parquet'
        episodes = pd.read_parquet(episode_path)
        episodes['data/chunk_index'] = 0
        episodes['data/file_index'] = 0
        episodes.loc[1] = episodes.loc[0]
        episodes.loc[1, 'episode_index'] = 1
        episodes.loc[1, 'length'] = 1
        episodes.to_parquet(episode_path)
        data_path = dataset / 'data/chunk-000/file-000.parquet'
        frames = pd.read_parquet(data_path)
        frames['task_index'] = 0
        frames.loc[1] = frames.loc[0]
        frames.loc[2] = frames.loc[0]
        frames.loc[2, 'episode_index'] = 1
        frames.to_parquet(data_path)
        (dataset / 'data/chunk-001/file-000.parquet').unlink()
        pd.DataFrame({'task_index': [0]}, index=['test-only']).to_parquet(
            dataset / 'meta/tasks.parquet'
        )
        params = {'repo_id': 'demo/three'}
        before = self.client.get(
            '/api/dataset/view/episodes', params=params
        ).json()['episodes']
        response = self.client.post('/api/dataset/view/episode-description', json={
            **params,
            'episode': 0,
            'token': before[0]['description_token'],
            'description': '把快递盒向左推',
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.post(
            '/api/dataset/view/apply-descriptions',
            json={**params, 'confirm': False},
        ).status_code, 400)
        response = self.client.post(
            '/api/dataset/view/apply-descriptions',
            json={**params, 'confirm': True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['applied'], 1)
        self.assertFalse((dataset / 'meta/rebot_episode_descriptions.json').exists())
        tasks = pd.read_parquet(dataset / 'meta/tasks.parquet')
        self.assertEqual(tasks.loc['把快递盒向左推', 'task_index'], 0)
        self.assertEqual(tasks['task_index'].tolist(), [0, 1])
        recorded = pd.read_parquet(data_path)
        self.assertEqual(recorded['task_index'].tolist(), [0, 0, 1])
        episodes = pd.read_parquet(episode_path)
        self.assertEqual(episodes.iloc[0]['tasks'], ['把快递盒向左推'])
        self.assertEqual(episodes.iloc[1]['tasks'], ['test-only'])
        backup = Path(response.json()['backup'])
        self.assertTrue((backup / 'manifest.json').is_file())
        self.assertTrue((backup / 'data/chunk-000/file-000.parquet').is_file())
        exported = self.client.get('/api/dataset/export', params=params)
        self.assertEqual(exported.status_code, 200, exported.text)
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            self.assertFalse(any(
                '.rebot_description_backup' in name for name in archive.namelist()
            ))
        refreshed = self.client.get(
            '/api/dataset/view/episodes', params=params
        ).json()['episodes']
        self.assertEqual(refreshed[0]['tasks'], ['把快递盒向左推'])
        self.assertFalse(refreshed[0]['description_edited'])


if __name__=='__main__':unittest.main()
