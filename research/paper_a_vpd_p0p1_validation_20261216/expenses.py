"""Time intervals from saved forward runs. Do not add a stage and its subcomponents."""
from diagnostics import rows,write,FOLD
def summaries():
    out=[]
    def add(group,task,name,wall,kind):
        out.append(dict(group=group,task=task,source=name,wall_s=wall,timing=kind))
    def total(name,*fields):
        return sum(float(a[k]) for a in rows(name) for k in fields if a.get(k))
    y=rows('yee_work')
    for name,k in [('development 40 to 80',[40,60,80]),('extra 100 to 120',[100,120])]:
        add('Y',name,'yee_work',sum(float(r['measured_work_s']) for r in y if r['dataset']=='development' and int(r['n']) in k),'sum elapsed')
    add('Y','curl verification','yee_stencil_verification',total('yee_stencil_verification','wall_s','setup_once_s'),'sum elapsed')
    times=[l.split() for l in (FOLD/'yee/kernel.log').read_text().splitlines() if l.startswith('complete ')]
    for line in times:add('Y','acquire '+line[1],'kernel.log',float(line[2]),'included in GPU acquisition')
    add('Y','GPU acquisition','kernel.log',float(times[-1][-1]),'one process with shared setup')
    for tag in ['ideal','edge02','edge05','long','twin','yie','strip','combo']:
        cost=sum(float(r['wall_s']) for r in rows('generation_costs') if r['instrument']==tag)
        add('Y' if tag=='yie' else 'E' if tag in ('long','twin') else 'H',tag,'generation_costs',cost,'sum of six workers')
    add('H','six walls both surfaces','wall_forward',sum(float(r['pair_wall_s']) for r in rows('wall_forward') if r['metal']=='cu' and int(r['tone'])==0),'sum of six pairs')
    for name,kind in [('wall_loaded','verification_s'),('wall_empty','verification_s'),('strip_setup','setup_s'),('strip_mesh_elapsed','inclusive_wall_s'),('strip_preliminary','wall_s')]:
        add('H',name,name,total(name,kind),'sum elapsed')
    add('H','gap subdivision','strip_subdivision',float(rows('strip_subdivision')[-1]['wall_elapsed']),'cumulative final')
    add('all','noise and calibration','packet_costs',total('packet_costs','seconds'),'sum elapsed')
    write('costs_forward',out)
if __name__=='__main__':summaries()
