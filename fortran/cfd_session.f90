module amgcl_cfd
    use iso_c_binding
    implicit none
    interface
        function amgcl_cfd_create(n,nnz,ptr,col,val,mode,history) bind(C) result(h)
            import
            integer(c_int), value :: n,mode,history
            integer(c_ptrdiff_t), value :: nnz
            integer(c_ptrdiff_t), intent(in) :: ptr(*),col(*)
            real(c_double), intent(in) :: val(*)
            type(c_ptr) :: h
        end function
        function amgcl_cfd_solve(h,n,rhs,x,it,rel) bind(C) result(status)
            import
            type(c_ptr),value :: h
            integer(c_int),value :: n
            real(c_double), intent(in) :: rhs(*)
            real(c_double), intent(out) :: x(*),rel
            integer(c_int), intent(out) :: it
            integer(c_int) :: status
        end function
        subroutine amgcl_cfd_destroy(h) bind(C)
            import
            type(c_ptr),value :: h
        end subroutine
    end interface
end module
