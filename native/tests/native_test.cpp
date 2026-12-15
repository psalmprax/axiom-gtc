#include "gtc.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#define CHECK(x) do { if(!(x)) {std::cerr << "failed line " << __LINE__ << '\n';return 1;} } while(0)
int main() {
    CHECK(gtc_abi_version()==10);
    size_t sh[]={2},ax[]={0}; const char* a[]={"1/2","2"},*b[]={"4","3"}; char* out=nullptr;
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==0);
    CHECK(out && std::strcmp(out,"8\n")==0);gtc_free(out);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,1,&out)==1 && !out);
    const char* bad[]={"1/0","2"};
    CHECK(gtc_contract(sh,1,bad,2,sh,1,b,2,ax,ax,1,2,&out)==1 && !out);
    CHECK(gtc_contract(sh,1,a,1,sh,1,b,2,ax,ax,1,2,&out)==1 && !out);
    size_t wrong[]={1};
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,wrong,ax,1,2,&out)==1 && !out);
    const char* s[]={"-2/3"},*t[]={"3/4"};
    CHECK(gtc_contract(nullptr,0,s,1,nullptr,0,t,1,nullptr,nullptr,0,1,&out)==0);
    CHECK(out && std::strcmp(out,"-1/2\n")==0);gtc_free(out);
    int64_t v=99;
    CHECK(gtc_valuation("8/9",2,&v)==0 && v==3);
    CHECK(gtc_valuation("0",2,&v)==1 && v==3);
    CHECK(gtc_valuation("2",4,&v)==1);
    CHECK(gtc_padic_abs("8/9",2,&out)==0 && !std::strcmp(out,"1/8\n"));gtc_free(out);
    const char* residues[]={"-1","-1"}, *moduli[]={"3","5"};
    CHECK(gtc_crt(residues,moduli,2,&out)==0 && !std::strcmp(out,"14\n15\n"));gtc_free(out);
    CHECK(gtc_crt_recover(residues,moduli,2,"-8","6",&out)==0 && !std::strcmp(out,"-1\n"));gtc_free(out);
    CHECK(gtc_crt_recover(residues,moduli,2,"-30","30",&out)==1 && !out);
    CHECK(gtc_rational_reconstruct("41","101","5","10",&out)==0 && !std::strcmp(out,"3/5\n"));gtc_free(out);
    CHECK(gtc_rational_reconstruct("60","101","5","10",&out)==0 && !std::strcmp(out,"-3/5\n"));gtc_free(out);
    CHECK(gtc_rational_reconstruct("1","100","5","10",&out)==1 && !out);
    CHECK(gtc_rational_reconstruct("2","101","1","1",&out)==1 && !out);
    const char* vals[]={"1","0","0","8"}; size_t rank=99;
    CHECK(gtc_finite_field_rank(vals,4,2,2,2,16,&rank)==0 && rank==1);
    CHECK(gtc_finite_field_rank(vals,4,2,2,3,16,&rank)==0 && rank==2);
    CHECK(gtc_finite_field_rank(vals,4,2,2,3,15,&rank)==1 && rank==2);
    size_t dims[]={1024,8,1024,8};
    CHECK(gtc_chain_plan(dims,4,1,8192,&out)==0 && !std::strcmp(out,"131072\n(0,(1,2))\n"));gtc_free(out);
    CHECK(gtc_chain_plan(dims,4,1,64,&out)==1 && !out);
    CHECK(gtc_smith_invariants(vals,4,2,2,100,&out)==0 && !std::strcmp(out,"1\n8\n"));gtc_free(out);
    CHECK(gtc_smith_invariants(vals,4,2,2,0,&out)==1 && !out);
    const char* coords[]={"0","0","3","0","0","4"};
    CHECK(gtc_planar_cost_interval(coords,3,2,40,&out)==0 && !std::strcmp(out,"6/1\n6/1\n"));gtc_free(out);
    CHECK(gtc_planar_cost_interval(coords,3,0,40,&out)==1 && !out);
    size_t small[]={2,3,2};
    const char* chain[]={"1","2","3","4","5","6","1","2","3","4","5","6"};
    CHECK(gtc_chain_live_plan(small,3,0,16,&out)==0 && !std::strcmp(out,"12\n16\n(0,1,0)\n"));gtc_free(out);
    CHECK(gtc_chain_live_plan(small,3,1,15,&out)==1 && !out);
    CHECK(gtc_chain_execute(small,3,chain,12,1,16,12,&out)==0 && !std::strcmp(out,"12\n16\n(0,1,0)\n22\n28\n49\n64\n"));gtc_free(out);
    CHECK(gtc_chain_execute(small,3,chain,12,0,16,11,&out)==1 && !out);
    CHECK(gtc_chain_execute(small,3,chain,11,0,16,12,&out)==1 && !out);
    size_t tradeoff[]={1,1,1,2,2};
    CHECK(gtc_chain_live_plan(tradeoff,5,2,12,&out)==0 && !std::strncmp(out,"7\n12\n",5));gtc_free(out);
    CHECK(gtc_chain_live_plan(tradeoff,5,2,13,&out)==0 && !std::strncmp(out,"7\n12\n",5));gtc_free(out);
    CHECK(gtc_chain_live_plan(tradeoff,5,2,11,&out)==1 && !out);
    CHECK(gtc_chain_live_plan(tradeoff,5,3,13,&out)==1 && !out);
    size_t true_tradeoff[]={1,1,1,3,2};
    CHECK(gtc_chain_live_plan(true_tradeoff,5,2,15,&out)==0 && !std::strncmp(out,"10\n15\n",6));gtc_free(out);
    CHECK(gtc_chain_live_plan(true_tradeoff,5,2,16,&out)==0 && !std::strncmp(out,"9\n16\n",5));gtc_free(out);
    const char* joint_values[]={"1","1","1","1","1","1","1","1"};
    CHECK(gtc_chain_execute(tradeoff,5,joint_values,8,2,12,7,&out)==0);gtc_free(out);
    CHECK(gtc_chain_execute(tradeoff,5,joint_values,8,2,12,6,&out)==1 && !out);
    CHECK(gtc_smith_form(vals,4,2,2,100,&out)==0 && !std::strcmp(out,"1\n0\n0\n8\n1\n0\n0\n1\n1\n0\n0\n1\n"));gtc_free(out);
    const char* nondiv[]={"6","0","0","10"};
    CHECK(gtc_smith_form(nondiv,4,2,2,1000,&out)==0 && !std::strncmp(out,"2\n0\n0\n30\n",9));gtc_free(out);
    CHECK(gtc_smith_form(nondiv,4,2,2,0,&out)==1 && !out);
    CHECK(gtc_padic_ring("1/3",nullptr,2,4,0,&out)==0 && !std::strcmp(out,"11\n"));gtc_free(out);
    CHECK(gtc_padic_ring("3","5",2,4,3,&out)==0 && !std::strcmp(out,"15\n"));gtc_free(out);
    CHECK(gtc_padic_ring("3","5",2,4,5,&out)==0 && !std::strcmp(out,"7\n"));gtc_free(out);
    CHECK(gtc_padic_ring("2",nullptr,2,4,4,&out)==1 && !out);
    CHECK(gtc_padic_ring("1/2",nullptr,2,4,0,&out)==1 && !out);
    CHECK(gtc_padic_ball("1/2",2,3,&out)==0 && !std::strcmp(out,"-1\n3\n1\n"));gtc_free(out);
    CHECK(gtc_padic_ball_op(2,-1,3,"1",0,0,nullptr,3,&out)==0 && !std::strcmp(out,"1\n5\n1\n"));gtc_free(out);
    CHECK(gtc_padic_ball_op(2,3,3,"0",0,0,nullptr,3,&out)==1 && !out);
    CHECK(gtc_padic_ball_op(2,0,3,"2",0,0,nullptr,3,&out)==1 && !out);
    size_t coords_sparse[]={0,1};const char* sv[]={"2","3"},*tv[]={"4","5"};
    CHECK(gtc_contract_sparse(sh,1,coords_sparse,sv,2,sh,1,coords_sparse,tv,2,ax,ax,1,2,1,&out)==0 && !std::strcmp(out,"\n23\n"));gtc_free(out);
    CHECK(gtc_contract_sparse(sh,1,coords_sparse,sv,2,sh,1,coords_sparse,tv,2,ax,ax,1,1,1,&out)==1 && !out);
    CHECK(gtc_contract_sparse(sh,1,nullptr,nullptr,0,sh,1,coords_sparse,tv,2,ax,ax,1,0,0,&out)==0 && !std::strcmp(out,""));gtc_free(out);
    size_t repeated[]={0,0};
    CHECK(gtc_contract_sparse(sh,1,repeated,sv,2,sh,1,coords_sparse,tv,2,ax,ax,1,4,1,&out)==1 && !out);
    // Check exact byte boundary, rejection without publication, invalid setter
    // and restoration. Applies to dense, sparse and small arithmetic outputs.
    const size_t default_limit=64U*1024U*1024U;
    CHECK(gtc_exchange_output_limit(2)==default_limit);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==0 && !std::strcmp(out,"8\n"));gtc_free(out);
    CHECK(gtc_exchange_output_limit(1)==2);
    CHECK(gtc_exchange_output_limit(0)==0 && gtc_exchange_output_limit(default_limit+1)==0);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==4 && !out);
    CHECK(gtc_crt(residues,moduli,2,&out)==4 && !out);
    CHECK(gtc_contract_sparse(sh,1,coords_sparse,sv,2,sh,1,coords_sparse,tv,2,ax,ax,1,2,1,&out)==4 && !out);
    CHECK(gtc_chain_execute(small,3,chain,12,1,16,12,&out)==4 && !out);
    CHECK(gtc_exchange_output_limit(default_limit)==1);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==0);gtc_free(out);
    // Aggregate input budget counts every parsed C string including NUL.
    CHECK(gtc_exchange_input_limit(10)==default_limit);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==0);gtc_free(out);
    CHECK(gtc_exchange_input_limit(7)==10);
    CHECK(gtc_contract(sh,1,a,2,sh,1,b,2,ax,ax,1,2,&out)==5 && !out);
    CHECK(gtc_exchange_input_limit(0)==0 && gtc_exchange_input_limit(default_limit+1)==0);
    CHECK(gtc_finite_field_rank(vals,4,2,2,3,16,&rank)==5 && rank==2);
    CHECK(gtc_exchange_input_limit(8)==7);
    CHECK(gtc_finite_field_rank(vals,4,2,2,3,16,&rank)==0 && rank==2);
    CHECK(gtc_exchange_input_limit(3)==8);
    int64_t input_v=99;
    CHECK(gtc_valuation("8",2,&input_v)==0 && input_v==3);
    CHECK(gtc_valuation("1024",2,&input_v)==5 && input_v==3);
    CHECK(gtc_padic_ring("3","5",2,4,3,&out)==5 && !out);
    CHECK(gtc_exchange_input_limit(default_limit)==3);
    CHECK(gtc_padic_ring("3","5",2,4,3,&out)==0);gtc_free(out);
    // Native planner exhaustion is distinct from mathematical infeasibility.
    size_t tiny[]={1,1,1,1};
    CHECK(gtc_exchange_candidate_limit(1)==2000000);
    CHECK(gtc_chain_live_plan(tiny,4,2,10,&out)==3 && !out);
    CHECK(gtc_chain_live_plan(tiny,3,2,10,&out)==0);gtc_free(out);
    CHECK(gtc_exchange_candidate_limit(0)==0);
    CHECK(gtc_exchange_candidate_limit(2000001)==0);
    CHECK(gtc_exchange_candidate_limit(2000000)==1);
    CHECK(gtc_exchange_state_limit(1)==100000);
    CHECK(gtc_chain_live_plan(tiny,4,2,10,&out)==3 && !out);
    CHECK(gtc_chain_live_plan(tiny,2,2,10,&out)==0);gtc_free(out);
    CHECK(gtc_exchange_state_limit(3)==1);
    CHECK(gtc_chain_live_plan(tiny,4,2,10,&out)==3 && !out);
    CHECK(gtc_exchange_state_limit(0)==0);
    CHECK(gtc_exchange_state_limit(100001)==0);
    CHECK(gtc_exchange_state_limit(100000)==3);
    CHECK(gtc_chain_live_plan(tiny,4,2,10,&out)==0);gtc_free(out);
    CHECK(gtc_chain_live_plan(tiny,4,2,3,&out)==1 && !out);
    const char* sites3[]={"0","0","0","4","0","0"};
    CHECK(gtc_mean_width_bounds(sites3,2,3,&out)==0 && !std::strcmp(out,"2/1\n2/1\n"));gtc_free(out);
    CHECK(gtc_mean_width_bounds(sites3,2,0,&out)==1 && !out);
    int64_t xs[]={INT64_MIN,INT64_MIN,2,3},ys[]={INT64_MIN,INT64_MIN,4,5};
    CHECK(gtc_dot_i64_batch(xs,ys,2,2,4,&out)==0 && !std::strcmp(out,"170141183460469231731687303715884105728\n23\n"));gtc_free(out);
    CHECK(gtc_exchange_input_limit(63)==default_limit);
    CHECK(gtc_dot_i64_batch(xs,ys,2,2,4,&out)==5 && !out);
    CHECK(gtc_exchange_input_limit(default_limit)==63);
    CHECK(gtc_dot_i64_batch(xs,ys,2,2,3,&out)==1 && !out);
    // Exercise the new matrix fast path under the sanitizer build.
    size_t sm_shape[]={2,2},sm_a[]={0,0,1,0,1,1},sm_b[]={0,0,1,0};
    size_t sm_ax[]={1},sm_bx[]={0};
    const char* sm_av[]={"1","1","-1"};const char* sm_bv[]={"1","1"};
    CHECK(gtc_contract_sparse(sm_shape,2,sm_a,sm_av,3,sm_shape,2,sm_b,sm_bv,2,sm_ax,sm_bx,1,3,2,&out)==0
          && !std::strcmp(out,"0,0\n1\n"));gtc_free(out);
    CHECK(gtc_contract_sparse(sm_shape,2,sm_a,sm_av,3,sm_shape,2,sm_b,sm_bv,2,sm_ax,sm_bx,1,3,1,&out)==1 && !out);
    const char* sm_big[]={"4611686018427387904","1","-1"};
    CHECK(gtc_contract_sparse(sm_shape,2,sm_a,sm_big,3,sm_shape,2,sm_b,sm_bv,2,sm_ax,sm_bx,1,3,2,&out)==0
          && !std::strcmp(out,"0,0\n4611686018427387904\n"));gtc_free(out);
    // Binary CSR exact result, rejection without publishing caller buffers.
    uint32_t csr_r[]={0,1},csr_c[]={0},csr_or[]={99,99},csr_oc[]={99};
    int64_t csr_v[]={3},csr_ov[]={99};size_t csr_count=99;
    CHECK(gtc_csr_matmul_i64(1,1,1,csr_r,csr_c,csr_v,1,csr_r,csr_c,csr_v,1,0,1,csr_or,csr_oc,csr_ov,1,&csr_count)==1);
    CHECK(csr_count==99 && csr_or[0]==99 && csr_oc[0]==99 && csr_ov[0]==99);
    CHECK(gtc_csr_matmul_i64(1,1,1,csr_r,csr_c,csr_v,1,csr_r,csr_c,csr_v,1,1,1,csr_or,csr_oc,csr_ov,1,&csr_count)==0);
    CHECK(csr_count==1 && csr_or[0]==0 && csr_or[1]==1 && csr_oc[0]==0 && csr_ov[0]==9);
    // Both row strategies must retain transient caps and no publication.
    const uint32_t ra[]={0,2},ca[]={0,1},rb[]={0,2,3};
    const int64_t va[]={2,-2},vb[]={3,5,3};
    for(size_t width:{size_t(12),size_t(100000)}){
        uint32_t cb[]={0,static_cast<uint32_t>(width-1),0};
        uint32_t rr[]={99,99},rc[]={99,99};int64_t rv[]={99,99};size_t cnt=99;
        CHECK(gtc_csr_matmul_i64(1,2,width,ra,ca,va,2,rb,cb,vb,3,3,1,rr,rc,rv,1,&cnt)==1);
        CHECK(cnt==99 && rr[0]==99 && rc[0]==99 && rv[0]==99);
        CHECK(gtc_csr_matmul_i64(1,2,width,ra,ca,va,2,rb,cb,vb,3,3,2,rr,rc,rv,2,&cnt)==0);
        CHECK(cnt==1 && rr[0]==0 && rr[1]==1 && rc[0]==width-1 && rv[0]==10);
    }
    // Bit-mask word boundaries, cancellation and transient cap.
    const uint32_t mask_ar[]={0,2},mask_ac[]={0,1},mask_br[]={0,4,7};
    const uint32_t mask_bc[]={0,63,64,129,0,64,129};
    const int64_t mask_av[]={2,-2},mask_bv[]={3,5,7,9,3,7,10};
    for(size_t width:{size_t(130),size_t(100000)}){
        uint32_t rr[]={99,99},rc[]={99,99,99,99};
        int64_t rv[]={99,99,99,99};size_t cnt=99;
        CHECK(gtc_csr_matmul_i64(1,2,width,mask_ar,mask_ac,mask_av,2,mask_br,mask_bc,mask_bv,7,7,3,rr,rc,rv,3,&cnt)==1);
        CHECK(cnt==99&&rr[0]==99&&rc[0]==99&&rv[0]==99);
        CHECK(gtc_csr_matmul_i64(1,2,width,mask_ar,mask_ac,mask_av,2,mask_br,mask_bc,mask_bv,7,7,4,rr,rc,rv,4,&cnt)==0);
        CHECK(cnt==2&&rr[0]==0&&rr[1]==2&&rc[0]==63&&rc[1]==129&&rv[0]==10&&rv[1]==-2);
    }
    // Direct publication when the structural bound fits; otherwise staged.
    const uint32_t direct_ar[]={0,2},direct_ac[]={0,1},direct_br[]={0,4,7};
    const uint32_t direct_bc[]={0,63,64,129,0,64,129};
    const int64_t direct_av[]={2,-2},direct_bv[]={3,5,7,9,3,7,10};
    for(size_t width:{size_t(130),size_t(100000)}){
        uint32_t rr[]={99,99},rc[7];int64_t rv[7];size_t cnt=99;
        for(size_t capacity:{size_t(4),size_t(7)}){
            std::fill(rc,rc+7,99);std::fill(rv,rv+7,99);
            CHECK(gtc_csr_matmul_i64(1,2,width,direct_ar,direct_ac,direct_av,2,direct_br,direct_bc,direct_bv,7,7,capacity,rr,rc,rv,capacity,&cnt)==0);
            CHECK(cnt==2&&rr[0]==0&&rr[1]==2&&rc[0]==63&&rc[1]==129&&rv[0]==10&&rv[1]==-2&&rc[2]==99);
        }
    }
    // Fixed-pattern reusable plan; capacity checks are conservative.
    const uint32_t plan_ar[]={0,2},plan_ac[]={0,1},plan_br[]={0,2,3},plan_bc[]={0,1,0};
    const int64_t plan_av[]={2,-2},plan_bv[]={3,5,3};
    void* plan_handle=nullptr;size_t plan_nnz=99,plan_products=99;
    CHECK(gtc_csr_plan_create(1,2,2,plan_ar,plan_ac,2,plan_br,plan_bc,3,3,2,&plan_handle,&plan_nnz,&plan_products)==0);
    CHECK(plan_handle&&plan_nnz==2&&plan_products==3);
    uint32_t plan_rr[]={99,99},plan_rc[]={99,99};int64_t plan_rv[]={99,99};size_t plan_count=99;
    CHECK(gtc_csr_plan_execute(plan_handle,plan_av,2,plan_bv,3,2,2,plan_rr,plan_rc,plan_rv,2,&plan_count)==1);
    CHECK(plan_count==99&&plan_rr[0]==99&&plan_rc[0]==99&&plan_rv[0]==99);
    CHECK(gtc_csr_plan_execute(plan_handle,plan_av,2,plan_bv,3,3,2,plan_rr,plan_rc,plan_rv,1,&plan_count)==4);
    CHECK(plan_count==99&&plan_rr[0]==99&&plan_rc[0]==99&&plan_rv[0]==99);
    CHECK(gtc_csr_plan_execute(plan_handle,plan_av,2,plan_bv,3,3,2,plan_rr,plan_rc,plan_rv,2,&plan_count)==0);
    CHECK(plan_count==1&&plan_rr[0]==0&&plan_rr[1]==1&&plan_rc[0]==1&&plan_rv[0]==10);
    // Aggregated coefficient validation must reject INT64_MIN without
    // signed negation, and leave all output buffers untouched.
    const int64_t min_plan_values[]={INT64_MIN,-2};
    plan_count=99;plan_rr[0]=99;plan_rc[0]=99;plan_rv[0]=99;
    CHECK(gtc_csr_plan_execute(plan_handle,min_plan_values,2,plan_bv,3,3,2,plan_rr,plan_rc,plan_rv,2,&plan_count)==1);
    CHECK(plan_count==99&&plan_rr[0]==99&&plan_rc[0]==99&&plan_rv[0]==99);
    gtc_csr_plan_free(plan_handle);
    gtc_csr_plan_free(nullptr);
    // Right-associated chain-vector action, transactional overflow rejection.
    const size_t chain_dims[]={1,1,1},chain_counts[]={1,1};
    const uint32_t chain_rp[]={0,1},chain_ci[]={0};
    const uint32_t* chain_rows[]={chain_rp,chain_rp};
    const uint32_t* chain_cols[]={chain_ci,chain_ci};
    int64_t chain_val[]={3};const int64_t* chain_values[]={chain_val,chain_val};
    const int64_t chain_x[]={2};int64_t chain_out[]={99};
    CHECK(gtc_csr_chain_apply_i64(2,chain_dims,chain_rows,chain_cols,chain_values,chain_counts,chain_x,1,1,chain_out,1)==1&&chain_out[0]==99);
    CHECK(gtc_csr_chain_apply_i64(2,chain_dims,chain_rows,chain_cols,chain_values,chain_counts,chain_x,1,2,chain_out,1)==0&&chain_out[0]==18);
    chain_out[0]=99;chain_val[0]=int64_t(1)<<31;
    CHECK(gtc_csr_chain_apply_i64(2,chain_dims,chain_rows,chain_cols,chain_values,chain_counts,chain_x,1,2,chain_out,1)==1&&chain_out[0]==99);
    // Hypersparse validation and zero shortcuts preserve rejection.
    const size_t hs_dims[]={8,3},hs_counts[]={2};
    uint32_t hs_rp[]={0,2,2,2,2,2,2,2,2},hs_ci[]={0,2};
    const uint32_t* hs_rows[]={hs_rp};const uint32_t* hs_cols[]={hs_ci};
    int64_t hs_vals[]={3,-3},hs_vec[]={2,0,2},hs_out[8];
    const int64_t* hs_values[]={hs_vals};
    auto hs_call=[&](){return gtc_csr_chain_apply_i64(1,hs_dims,hs_rows,hs_cols,hs_values,hs_counts,hs_vec,3,2,hs_out,8);};
    auto hs_unchanged=[&](){return std::all_of(hs_out,hs_out+8,[](int64_t a){return a==99;});};
    std::fill_n(hs_out,8,99);hs_rp[1]=3;
    CHECK(hs_call()==1&&hs_unchanged());hs_rp[1]=2;
    hs_ci[1]=0;CHECK(hs_call()==1&&hs_unchanged());
    hs_ci[1]=3;CHECK(hs_call()==1&&hs_unchanged());hs_ci[1]=2;
    hs_vec[0]=hs_vec[2]=0;hs_vals[1]=0;
    CHECK(hs_call()==1&&hs_unchanged());hs_vals[1]=-3;
    CHECK(hs_call()==0&&std::all_of(hs_out,hs_out+8,[](int64_t a){return a==0;}));
    const size_t zo_dims[]={1,1,1},zo_counts[]={0,1};
    const uint32_t zo_r0[]={0,0},zo_r1[]={0,1},zo_ci[]={0};
    const uint32_t* zo_rows[]={zo_r0,zo_r1};const uint32_t* zo_cols[]={nullptr,zo_ci};
    const int64_t zo_large[]={INT64_MAX},zo_vec[]={2};const int64_t* zo_vals[]={nullptr,zo_large};
    int64_t zo_out=99;
    CHECK(gtc_csr_chain_apply_i64(2,zo_dims,zo_rows,zo_cols,zo_vals,zo_counts,zo_vec,1,1,&zo_out,1)==1&&zo_out==99);
    // Owned chain snapshot, compact nonempty rows and transactional execution.
    const size_t pc_dims[]={8,3},pc_counts[]={2};
    uint32_t pc_rp[]={0,2,2,2,2,2,2,2,2},pc_ci[]={0,2};
    int64_t pc_vals[]={3,-3};const int64_t* pc_values[]={pc_vals};
    const uint32_t* pc_rows[]={pc_rp};const uint32_t* pc_cols[]={pc_ci};
    void* pc_handle=nullptr;size_t pc_payload=99;
    CHECK(gtc_csr_chain_plan_create(1,pc_dims,pc_rows,pc_cols,pc_values,pc_counts,2,&pc_handle,&pc_payload)==0);
    CHECK(pc_handle&&pc_payload==36);
    pc_vals[0]=0;pc_ci[1]=99;pc_rp[1]=0;
    int64_t pc_x[]={2,0,1},pc_out[8];std::fill_n(pc_out,8,99);
    CHECK(gtc_csr_chain_plan_execute(pc_handle,pc_x,3,1,pc_out,8)==1&&pc_out[0]==99);
    CHECK(gtc_csr_chain_plan_execute(pc_handle,pc_x,3,2,pc_out,8)==0&&pc_out[0]==3);
    CHECK(std::all_of(pc_out+1,pc_out+8,[](int64_t x){return x==0;}));
    pc_x[0]=INT64_MIN;std::fill_n(pc_out,8,99);
    CHECK(gtc_csr_chain_plan_execute(pc_handle,pc_x,3,2,pc_out,8)==1&&
          std::all_of(pc_out,pc_out+8,[](int64_t x){return x==99;}));
    gtc_csr_chain_plan_free(pc_handle);gtc_csr_chain_plan_free(nullptr);
    pc_handle=nullptr;pc_payload=99;
    CHECK(gtc_csr_chain_plan_create(1,pc_dims,pc_rows,pc_cols,pc_values,pc_counts,2,&pc_handle,&pc_payload)==1&&!pc_handle&&pc_payload==99);
    // Batch action shares the immutable chain; late overflow rejects every lane.
    const size_t bc_dims[]={1,1,1},bc_counts[]={1,1};
    const uint32_t bc_rp[]={0,1},bc_ci[]={0};
    const uint32_t* bc_rows[]={bc_rp,bc_rp};const uint32_t* bc_cols[]={bc_ci,bc_ci};
    const int64_t bc_v[]={int64_t(1)<<31};const int64_t* bc_vals[]={bc_v,bc_v};
    void* bc_handle=nullptr;size_t bc_payload=0;
    CHECK(gtc_csr_chain_plan_create(2,bc_dims,bc_rows,bc_cols,bc_vals,bc_counts,2,&bc_handle,&bc_payload)==0);
    int64_t bc_x[16],bc_y[16];std::fill_n(bc_x,16,1);std::fill_n(bc_y,16,99);
    bc_x[15]=2;
    CHECK(gtc_csr_chain_plan_execute_batch(bc_handle,bc_x,16,16,32,bc_y,16)==1&&
        std::all_of(bc_y,bc_y+16,[](int64_t x){return x==99;}));
    bc_x[15]=INT64_MIN;
    CHECK(gtc_csr_chain_plan_execute_batch(bc_handle,bc_x,16,16,32,bc_y,16)==1&&
        std::all_of(bc_y,bc_y+16,[](int64_t x){return x==99;}));
    bc_x[15]=1;
    CHECK(gtc_csr_chain_plan_execute_batch(bc_handle,bc_x,16,16,31,bc_y,16)==1&&
        std::all_of(bc_y,bc_y+16,[](int64_t x){return x==99;}));
    CHECK(gtc_csr_chain_plan_execute_batch(bc_handle,bc_x,16,16,32,bc_y,16)==0&&
        std::all_of(bc_y,bc_y+16,[](int64_t x){return x==(int64_t(1)<<62);}));
    gtc_csr_chain_plan_free(bc_handle);
    std::cout << "Native ABI contraction, arithmetic and geometry checks passed\n";
}
