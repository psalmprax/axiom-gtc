//! Standalone Rust latent transformer, same weight layout as C++.
//! Safe slice-based core; raw pointers confined to the C ABI.
use std::slice;
use std::ffi::c_void;
struct Engine {
 v:usize,d:usize,l:usize,r:usize,m:usize,cap:usize,pos:usize,
 weights:Vec<f32>,keys:Vec<f32>,values:Vec<f32>,
 x:Vec<f32>,u:Vec<f32>,q:Vec<f32>,ql:Vec<f32>,k:Vec<f32>,val:Vec<f32>,
 z:Vec<f32>,t:Vec<f32>,h:Vec<f32>,a:Vec<f32>,score:Vec<f32>,out:Vec<f32>,
}
fn linear(w:&[f32],x:&[f32],y:&mut[f32],bias:Option<&[f32]>) {
 let n=x.len();
 for (j,out) in y.iter_mut().enumerate() {
  let row=&w[j*n..(j+1)*n];
  let(mut a,mut b,mut c,mut d)=(0f32,0f32,0f32,0f32);
  let mut i=0;
  while i+4<=n {a+=row[i]*x[i];b+=row[i+1]*x[i+1];c+=row[i+2]*x[i+2];d+=row[i+3]*x[i+3];i+=4;}
  let mut s=(a+b)+(c+d);
  while i<n {s+=row[i]*x[i];i+=1;}
  *out=s+bias.map_or(0.,|b|b[j]);
 }
}
fn norm(g:&[f32],b:&[f32],x:&[f32],y:&mut[f32]){
 let d=x.len() as f64;
 let mean=x.iter().map(|&z|z as f64).sum::<f64>()/d;
 let var=x.iter().map(|&z|{let a=z as f64-mean;a*a}).sum::<f64>()/d;
 let inv=1.0/(var+1e-5).sqrt();
 for i in 0..x.len(){y[i]=((x[i] as f64-mean)*inv) as f32*g[i]+b[i];}
}
#[link(name="m")]
extern "C" {fn erff(x:f32)->f32;}
fn take<'a>(w:&'a[f32],off:&mut usize,n:usize)->&'a[f32]{let s=*off;*off+=n;&w[s..s+n]}
impl Engine {
 fn new(w:&[f32],v:usize,d:usize,l:usize,r:usize,m:usize,cap:usize)->Self{
  Self{v,d,l,r,m,cap,pos:0,weights:w.to_vec(),keys:vec![0.;l*cap*r],values:vec![0.;l*cap*r],x:vec![0.;d],u:vec![0.;d],q:vec![0.;d],ql:vec![0.;r],k:vec![0.;r],val:vec![0.;r],z:vec![0.;r],t:vec![0.;d],h:vec![0.;4*d],a:vec![0.;m],score:vec![0.;cap],out:vec![0.;v]}
 }
 fn token(&mut self,id:usize,emit:bool)->bool{
  let(d,r,m)=(self.d,self.r,self.m);let w=&self.weights;let pos=self.pos;
  for i in 0..d{self.x[i]=w[id*d+i]+w[self.v*d+pos*d+i];}
  let mut off=(self.v+self.cap)*d;
  for layer in 0..self.l{
   let g=take(w,&mut off,d);let b=take(w,&mut off,d);norm(g,b,&self.x,&mut self.u);
   linear(take(w,&mut off,d*d),&self.u,&mut self.q,None);
   linear(take(w,&mut off,r*d),&self.u,&mut self.k,None);
   linear(take(w,&mut off,r*d),&self.u,&mut self.val,None);
   let ko=take(w,&mut off,d*r);self.ql.fill(0.);
   for i in 0..d{for j in 0..r{self.ql[j]+=self.q[i]*ko[i*r+j];}}
   let base=layer*self.cap*r;
   self.keys[base+pos*r..base+(pos+1)*r].copy_from_slice(&self.k);
   self.values[base+pos*r..base+(pos+1)*r].copy_from_slice(&self.val);
   let mut mx=f32::NEG_INFINITY;let scale=1./(d as f32).sqrt();
   for j in 0..=pos{
    self.score[j]=self.ql.iter().zip(&self.keys[base+j*r..base+(j+1)*r]).map(|(a,b)|a*b).sum::<f32>()*scale;
    mx=mx.max(self.score[j]);
   }
   let mut den=0f64;for j in 0..=pos{self.score[j]=(self.score[j]-mx).exp();den+=self.score[j] as f64;}
   self.z.fill(0.);
   for j in 0..=pos{let p=(self.score[j] as f64/den) as f32;for i in 0..r{self.z[i]+=p*self.values[base+j*r+i];}}
   linear(take(w,&mut off,d*r),&self.z,&mut self.t,None);
   linear(take(w,&mut off,d*d),&self.t,&mut self.u,None);
   for i in 0..d{self.x[i]+=self.u[i];}
   let g=take(w,&mut off,d);let b=take(w,&mut off,d);norm(g,b,&self.x,&mut self.u);
   linear(take(w,&mut off,m*d),&self.u,&mut self.a,None);
   let p=take(w,&mut off,4*d*m);let b=take(w,&mut off,4*d);linear(p,&self.a,&mut self.h,Some(b));
   for a in &mut self.h{*a=0.5**a*(1.+unsafe{erff(*a*std::f32::consts::FRAC_1_SQRT_2)});}
   linear(take(w,&mut off,m*4*d),&self.h,&mut self.a,None);
   let p=take(w,&mut off,d*m);let b=take(w,&mut off,d);linear(p,&self.a,&mut self.u,Some(b));
   for i in 0..d{self.x[i]+=self.u[i];}
  }
  if !self.x.iter().all(|v|v.is_finite()){return false;}
  if emit{
   norm(take(w,&mut off,d),take(w,&mut off,d),&self.x,&mut self.u);
   linear(&w[..self.v*d],&self.u,&mut self.out,None);
   if !self.out.iter().all(|v|v.is_finite()){return false;}
  }
  self.pos+=1;true
 }
}
// SAFETY: caller provides valid aligned non-overlapping slices with declared
// lengths, serialized access to a live handle, and exactly one destroy.
#[no_mangle] pub unsafe extern "C" fn gtc_latent_create(w:*const f32,n:usize,v:usize,d:usize,l:usize,r:usize,m:usize,cap:usize)->*mut c_void{
 if w.is_null()||!w.is_aligned()||!(2..=65536).contains(&v)||!(2..=512).contains(&d)||!(1..=16).contains(&l)||r==0||r>d||m==0||m>d||!(1..=4096).contains(&cap){return std::ptr::null_mut();}
 let expected=v*d+cap*d+l*(2*d*d+4*d*r+10*d*m+9*d)+2*d;
 if n!=expected||n>50_000_000||l*cap*r>10_000_000{return std::ptr::null_mut();}
 let w=slice::from_raw_parts(w,n);if !w.iter().all(|a|a.is_finite()){return std::ptr::null_mut();}
 Box::into_raw(Box::new(Engine::new(w,v,d,l,r,m,cap))).cast()
}
#[no_mangle] pub unsafe extern "C" fn gtc_latent_destroy(h:*mut c_void){if !h.is_null(){drop(Box::from_raw(h.cast::<Engine>()));}}
#[no_mangle] pub unsafe extern "C" fn gtc_latent_weight_bytes(h:*mut c_void)->usize{if h.is_null(){0}else{(*h.cast::<Engine>()).weights.len()*4}}
#[no_mangle] pub unsafe extern "C" fn gtc_latent_reset(h:*mut c_void)->i32{if h.is_null(){return 1;}(*h.cast::<Engine>()).pos=0;0}
#[no_mangle] pub unsafe extern "C" fn gtc_latent_run(h:*mut c_void,ids:*const i64,count:usize,out:*mut f32,out_n:usize,last:i32)->i32{
 if h.is_null()||ids.is_null()||out.is_null()||!ids.is_aligned()||!out.is_aligned()||count==0||!(0..=1).contains(&last){return 1;}
 let e=&mut *h.cast::<Engine>();
 if count>e.cap-e.pos||out_n!=if last==1{e.v}else{count*e.v}||out_n>20_000_000{return 1;}
 let ids=slice::from_raw_parts(ids,count);
 if ids.iter().any(|&i|i<0||i as usize>=e.v){return 1;}
 let y=slice::from_raw_parts_mut(out,out_n);let before=e.pos;
 for (i,&id) in ids.iter().enumerate(){
  if !e.token(id as usize,last==0||i+1==count){e.pos=before;return 2;}
  if last==0||i+1==count{let s=if last==1{0}else{i*e.v};y[s..s+e.v].copy_from_slice(&e.out);}
 }
 0
}
