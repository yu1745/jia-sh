from train import *
if __name__=='__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        teacher=load('joint','cuda').requires_grad_(False)
        data=dataset(teacher)
        for seed in [907,177]:
            for mode in ['base','wide_data','large']:
                name=mode+str(seed)
                if not (H/(name+'.csv')).exists():
                    fit(name,data,teacher,seed=seed)
