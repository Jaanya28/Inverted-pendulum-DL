import unittest
import numpy as np
import torch
from models.selector.model import TemporalSelector, choose, error_targets, features
from models.selector.experiment import window_array, sensor_columns, corrupt
import pandas as pd

class SelectorTests(unittest.TestCase):
    def test_future_samples_cannot_change_past_scores(self):
        torch.manual_seed(3)
        model=TemporalSelector(14).eval()
        x=torch.randn(2,20,14)
        changed=x.clone();changed[:,10:]=999
        with torch.no_grad():
            torch.testing.assert_close(model.sequence(x)[:,:10],model.sequence(changed)[:,:10])

    def test_no_gyro_features_have_no_hidden_gyro_path(self):
        self.assertEqual(sensor_columns('B'),['acc_x','acc_y','torque'])
        x=features(np.ones((10,3)),np.ones((10,5,2)))
        self.assertEqual(x.shape,(10,13))

    def test_error_labels_are_scaled_and_choose_whole_expert(self):
        truth=np.zeros((3,2));pred=np.zeros((3,5,2));pred[:,0,:]=[2,4]
        scores=error_targets(pred,truth,np.array([2,4]))
        np.testing.assert_allclose(scores[:,0],np.log(2))
        np.testing.assert_array_equal(choose(scores),[1,1,1])

    def test_holding_time_prevents_rapid_switching(self):
        scores=np.ones((10,5))*9;scores[:3,0]=0;scores[3:,1]=0
        np.testing.assert_array_equal(choose(scores,hold=5),[0]*5+[1]*5)

    def test_windows_are_causal_and_noise_preserves_targets(self):
        a=np.arange(40).reshape(20,2)
        w=window_array(a,7)
        np.testing.assert_array_equal(w[2],a[2:9])
        frame=pd.DataFrame(dict(acc_x=np.zeros(20),acc_y=np.zeros(20),gyro_z=np.zeros(20),true_theta=a[:,0],true_omega=a[:,1]))
        changed=corrupt(frame,'noise',3)
        np.testing.assert_array_equal(changed[['true_theta','true_omega']],frame[['true_theta','true_omega']])
        self.assertFalse(np.array_equal(changed.acc_x,frame.acc_x))

if __name__=='__main__':unittest.main()

class SplitIsolationTests(unittest.TestCase):
    def test_training_statistics_ignore_heldout_labels_and_sensors(self):
        from models.selector.experiment import stats
        def frame(value):
            return pd.DataFrame({k:np.arange(10)+value for k in ['acc_x','acc_y','gyro_z','torque','true_theta','true_omega']})
        episodes={1:frame(0),2:frame(1),3:frame(2),4:frame(3),5:frame(4)}
        before=stats(episodes,[1,2],'B')
        episodes[3]=frame(1e8);episodes[4]=frame(-1e8);episodes[5]=frame(1e9)
        self.assertEqual(before,stats(episodes,[1,2],'B'))

    def test_episode_windows_are_built_independently(self):
        from models.selector.experiment import arrays,stats
        def frame(offset):
            values=np.arange(60)+offset
            return pd.DataFrame({k:values for k in ['acc_x','acc_y','gyro_z','torque','true_theta','true_omega']})
        episodes={1:frame(0),2:frame(1000)};norm=stats(episodes,[1,2],'A')
        x,y=arrays(episodes,[1,2],norm,'clean',0)
        self.assertEqual(len(x),22)
        self.assertTrue(np.all(np.diff(x[:,:,0],axis=1)>0))
        self.assertLess(np.max(np.diff(x[:,:,0],axis=1)),.01)

class OnlineInferenceTests(unittest.TestCase):
    def test_online_matches_offline_and_ignores_gyro_in_B(self):
        import json
        import tempfile
        from pathlib import Path
        from models.selector.experiment import Expert,make_case,score_case
        from models.selector.inference import SelectedEstimator
        from models.selector.model import CANDIDATES
        torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);directory=root/'selectors/B_mixed';directory.mkdir(parents=True)
            (root/'experts').mkdir()
            experts={}
            norm=dict(columns=sensor_columns('B'),x_mean=[0.,0.,0.],x_std=[1.,1.,1.],y_mean=[0.,0.],y_std=[1.,1.])
            for name in CANDIDATES[:-1]:
                model=Expert(name,3,hidden=4).eval();experts[name]=(model,norm)
                destination=root/'experts'/f'B_{name}';destination.mkdir()
                torch.save(dict(config=model.config,state=model.state_dict(),normalization=norm),destination/'model.pt')
            ekf=dict(subset='B',q_diag=[1e-6,1e-6],r_diag=[.1,.1])
            (root/'experts/B_ekf.json').write_text(json.dumps(ekf))
            selector=TemporalSelector(13).eval()
            torch.save(dict(config=selector.config,state=selector.state_dict(),input_mean=[0.]*13,input_std=[1.]*13),directory/'selector.pt')
            (directory/'policy.json').write_text(json.dumps(dict(margin=.05,hold=10)))
            n=70
            frame=pd.DataFrame(dict(timestamp=np.arange(n)*.01,acc_x=np.zeros(n),acc_y=np.ones(n)*9.81,
                                    gyro_z=np.zeros(n),torque=np.zeros(n),sensor_valid=np.ones(n),true_theta=np.zeros(n),true_omega=np.zeros(n)))
            case=make_case({1:frame},1,'B','clean',0,experts,ekf)
            scores,pred,truth=score_case(case,selector,np.zeros(13),np.ones(13))
            selected=choose(scores,.05,10)
            pipeline=SelectedEstimator(root,'B','mixed');outputs=[]
            for i,row in frame.iterrows():
                result=pipeline.step(dict(acc_x=row.acc_x,acc_y=row.acc_y,gyro_z=float('nan')),row.torque)
                if i<55:self.assertIsNone(result)
                else:outputs.append(result)
            self.assertEqual(len(outputs),15)
            np.testing.assert_allclose([r['log_error_scores'] for r in outputs],scores,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose([[r['theta'],r['omega']] for r in outputs],pred[np.arange(len(pred)),selected],rtol=1e-5,atol=1e-6)
            pipeline.reset();self.assertIsNone(pipeline.step(dict(acc_x=0.,acc_y=9.81),0.))
