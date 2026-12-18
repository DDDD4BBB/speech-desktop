use anyhow::{bail, ensure, Context, Result};
use libloading::Library;
use speech_acoustic::TensorData;
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

type Handle = *mut c_void;
type Destroy = unsafe extern "C" fn(Handle) -> i32;

struct Owned(NonNull<c_void>, Destroy);

impl Owned {
    fn new(make: impl FnOnce(*mut Handle) -> Result<()>, destroy: Destroy) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        make(&mut handle)?;
        Ok(Self(
            NonNull::new(handle).context("MIGraphX returned a null handle")?,
            destroy,
        ))
    }
    fn raw(&self) -> Handle {
        self.0.as_ptr()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: this handle is owned and its library outlives it.
        unsafe { (self.1)(self.raw()) };
    }
}

macro_rules! api {
    ($($name:ident($($arg:ty),*);)*) => {
        pub struct Api {
            $($name: unsafe extern "C" fn($($arg),*) -> i32,)*
            _library: Library,
            #[cfg(windows)]
            _gpu: Library,
        }

        impl Api {
            pub fn open(path: &Path) -> Result<Self> {
                // SAFETY: load the native MIGraphX C library, whose exported
                // functions below use the signatures from migraphx/migraphx.h.
                unsafe {
                    #[cfg(windows)]
                    let library: Library = libloading::os::windows::Library::load_with_flags(path, 0x1100)?.into();
                    #[cfg(windows)]
                    let gpu: Library = libloading::os::windows::Library::load_with_flags(path.with_file_name("migraphx_gpu.dll"), 0x1100)?.into();
                    #[cfg(not(windows))]
                    let library = Library::new(path)?;
                    Ok(Self {
                        $($name: *library.get(concat!("migraphx_", stringify!($name), "\0").as_bytes())?,)*
                        _library: library,
                        #[cfg(windows)]
                        _gpu: gpu,
                    })
                }
            }
        }
    };
}

macro_rules! call {
    ($api:expr, $name:ident($($arg:expr),* $(,)?)) => {{
        // SAFETY: callers supply valid handles from the same API and buffers
        // live for the duration required by the MIGraphX C API.
        let status = unsafe { ($api.$name)($($arg),*) };
        if status == 0 { Ok(()) } else {
            Err(anyhow::anyhow!("MIGraphX {} failed ({status})", stringify!($name)))
        }
    }};
}

api! {
    onnx_options_create(*mut Handle);
    onnx_options_destroy(Handle);
    parse_onnx(*mut Handle, *const c_char, Handle);
    target_create(*mut Handle, *const c_char);
    target_destroy(Handle);
    compile_options_create(*mut Handle);
    compile_options_destroy(Handle);
    compile_options_set_offload_copy(Handle, bool);
    compile_options_set_fast_math(Handle, bool);
    program_destroy(Handle);
    file_options_create(*mut Handle);
    file_options_destroy(Handle);
    file_options_set_file_format(Handle, *const c_char);
    load(*mut Handle, *const c_char, Handle);
    save(Handle, *const c_char, Handle);
    program_compile(Handle, Handle, Handle);
    program_get_parameter_shapes(*mut Handle, Handle);
    program_parameter_shapes_destroy(Handle);
    program_parameter_shapes_size(*mut usize, Handle);
    program_parameter_shapes_get(*mut Handle, Handle, *const c_char);
    program_parameters_create(*mut Handle);
    program_parameters_destroy(Handle);
    program_parameters_add(Handle, *const c_char, Handle);
    argument_create(*mut Handle, Handle, *mut c_char);
    argument_destroy(Handle);
    argument_shape(*mut Handle, Handle);
    argument_buffer(*mut *mut c_char, Handle);
    shape_type(*mut i32, Handle);
    shape_lengths(*mut *const usize, *mut usize, Handle);
    shape_elements(*mut usize, Handle);
    shape_index(*mut usize, Handle, usize);
    shape_standard(*mut bool, Handle);
    program_run(*mut Handle, Handle, Handle);
    arguments_destroy(Handle);
    arguments_size(*mut usize, Handle);
    arguments_get(*mut Handle, Handle, usize);
}

// migraphx_shape_datatype_t in the C ABI with tuple and fp4x2 first.
const FLOAT: i32 = 4;
const INT64: i32 = 11;

fn lengths(api: &Api, shape: Handle) -> Result<Vec<usize>> {
    let (mut lengths, mut rank) = (std::ptr::null(), 0);
    call!(api, shape_lengths(&mut lengths, &mut rank, shape))?;
    if rank == 0 {
        return Ok(Vec::new());
    }
    ensure!(!lengths.is_null(), "missing MIGraphX dimensions");
    // SAFETY: MIGraphX owns rank elements of shape metadata for this call.
    Ok(unsafe { std::slice::from_raw_parts(lengths, rank) }.to_vec())
}

#[derive(Clone)]
enum Data {
    Float(Vec<f32>),
    Integer(Vec<i64>),
}

#[derive(Clone)]
pub struct Tensor {
    dims: Vec<usize>,
    data: Data,
}

impl Tensor {
    fn copy_from(&mut self, source: &Self) -> Result<()> {
        match (&mut self.data, &source.data) {
            (Data::Float(dst), Data::Float(src)) if dst.len() == src.len() => {
                dst.copy_from_slice(src);
            }
            (Data::Integer(dst), Data::Integer(src)) if dst.len() == src.len() => {
                dst.copy_from_slice(src);
            }
            _ => bail!("incompatible MIGraphX ports"),
        }
        Ok(())
    }
}

impl TensorData for Tensor {
    fn floats(&self) -> Result<&[f32]> {
        match &self.data {
            Data::Float(v) => Ok(v),
            Data::Integer(_) => bail!("expected a float tensor"),
        }
    }

    fn integers(&self) -> Result<&[i64]> {
        match &self.data {
            Data::Integer(v) => Ok(v),
            Data::Float(_) => bail!("expected an integer tensor"),
        }
    }

    fn dims(&self) -> Result<Vec<i64>> {
        self.dims.iter().map(|&d| Ok(i64::try_from(d)?)).collect()
    }
}

pub struct Graph {
    program: Owned,
    _shapes: Owned,
    inputs: Vec<(CString, Handle, Tensor)>,
    outputs: Vec<Tensor>,
    devices: [String; 1],
    hip: Arc<super::Hip>,
    index: i32,
    api: Arc<Api>,
}

fn compile_program(api: &Api, path: &Path) -> Result<Owned> {
    let filename = CString::new(path.to_str().context("non-Unicode model path")?)?;
    let options = Owned::new(
        |p| call!(api, onnx_options_create(p)),
        api.onnx_options_destroy,
    )?;
    let program = Owned::new(
        |p| call!(api, parse_onnx(p, filename.as_ptr(), options.raw())),
        api.program_destroy,
    )
    .with_context(|| format!("parse {}", path.display()))?;
    let target = Owned::new(
        |p| call!(api, target_create(p, c"gpu".as_ptr())),
        api.target_destroy,
    )?;
    let compile = Owned::new(
        |p| call!(api, compile_options_create(p)),
        api.compile_options_destroy,
    )?;
    call!(api, compile_options_set_offload_copy(compile.raw(), true))?;
    call!(api, compile_options_set_fast_math(compile.raw(), false))?;
    call!(
        api,
        program_compile(program.raw(), target.raw(), compile.raw())
    )
    .with_context(|| format!("compile {}", path.display()))?;
    Ok(program)
}

fn cached_program(api: &Api, source: &Path, cache: Option<&Path>) -> Result<Owned> {
    let Some(cache) = cache else {
        return compile_program(api, source);
    };
    match cache_program(api, source, cache) {
        Ok(program) => program,
        Err(error) => {
            eprintln!("MIGraphX cache unavailable: {error:#}");
            compile_program(api, source)
        }
    }
}

fn cache_program(api: &Api, source: &Path, cache: &Path) -> Result<Result<Owned>> {
    use std::fs::{self, File};
    let parent = cache.parent().context("missing cache directory")?;
    fs::create_dir_all(parent)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(cache.with_extension("lock"))?;
    lock.lock()?;
    let options = Owned::new(
        |p| call!(api, file_options_create(p)),
        api.file_options_destroy,
    )?;
    call!(
        api,
        file_options_set_file_format(options.raw(), c"msgpack".as_ptr())
    )?;
    let filename = CString::new(cache.to_str().context("non-Unicode cache path")?)?;
    if cache.is_file() {
        match Owned::new(
            |p| call!(api, load(p, filename.as_ptr(), options.raw())),
            api.program_destroy,
        ) {
            Ok(program) => {
                if std::env::var_os("SPEECH_ROCM_CACHE_TRACE").is_some() {
                    eprintln!("MIGraphX cache hit: {}", source.display());
                }
                return Ok(Ok(program));
            }
            Err(error) => {
                eprintln!("MIGraphX cache invalid: {error:#}");
                fs::remove_file(cache)?;
            }
        }
    }
    let program = match compile_program(api, source) {
        Ok(program) => program,
        Err(error) => return Ok(Err(error)),
    };
    let staged = cache.with_extension("tmp");
    let name = CString::new(staged.to_str().context("non-Unicode staging path")?)?;
    let save = call!(api, save(program.raw(), name.as_ptr(), options.raw()))
        .and_then(|()| Ok(fs::rename(&staged, cache)?));
    if let Err(error) = save {
        let _ = fs::remove_file(&staged);
        eprintln!("MIGraphX cache save failed: {error:#}");
    } else if std::env::var_os("SPEECH_ROCM_CACHE_TRACE").is_some() {
        eprintln!("MIGraphX cache stored: {}", source.display());
    }
    Ok(Ok(program))
}

impl Graph {
    pub fn load(
        api: Arc<Api>,
        hip: Arc<super::Hip>,
        path: &Path,
        index: i32,
        cache: Option<&Path>,
    ) -> Result<Self> {
        hip.select(index)?;
        let program = cached_program(&api, path, cache)?;
        let shapes = Owned::new(
            |p| call!(api, program_get_parameter_shapes(p, program.raw())),
            api.program_parameter_shapes_destroy,
        )?;
        let mut count = 0;
        call!(api, program_parameter_shapes_size(&mut count, shapes.raw()))?;
        let mut inputs = Vec::with_capacity(count);
        for i in 0..count {
            let name = CString::new(format!("input_{i}"))?;
            let mut shape = std::ptr::null_mut();
            call!(
                api,
                program_parameter_shapes_get(&mut shape, shapes.raw(), name.as_ptr())
            )?;
            let dims = lengths(&api, shape)?;
            let (mut ty, mut elements, mut standard) = (0, 0, false);
            call!(api, shape_type(&mut ty, shape))?;
            call!(api, shape_elements(&mut elements, shape))?;
            call!(api, shape_standard(&mut standard, shape))?;
            ensure!(standard, "non-contiguous MIGraphX input");
            let data = match ty {
                FLOAT => Data::Float(vec![0.; elements]),
                INT64 => Data::Integer(vec![0; elements]),
                _ => bail!("unsupported MIGraphX input type {ty}"),
            };
            inputs.push((name, shape, Tensor { dims, data }));
        }
        Ok(Self {
            program,
            _shapes: shapes,
            inputs,
            outputs: Vec::new(),
            devices: [format!("ROCm.{index}")],
            hip,
            index,
            api,
        })
    }

    fn read_output(&self, argument: Handle) -> Result<Tensor> {
        let api = &self.api;
        let (mut shape, mut buffer) = (std::ptr::null_mut(), std::ptr::null_mut());
        call!(api, argument_shape(&mut shape, argument))?;
        call!(api, argument_buffer(&mut buffer, argument))?;
        let (mut ty, mut count) = (0, 0);
        call!(api, shape_type(&mut ty, shape))?;
        call!(api, shape_elements(&mut count, shape))?;
        ensure!(
            count == 0 || !buffer.is_null(),
            "missing MIGraphX output buffer"
        );
        // SAFETY: offload_copy returns host buffers valid for the lifetime of the argument.
        let data = match ty {
            FLOAT => Data::Float(unsafe { read_elements(api, shape, buffer.cast(), count)? }),
            INT64 => Data::Integer(unsafe { read_elements(api, shape, buffer.cast(), count)? }),
            _ => bail!("unsupported MIGraphX output type {ty}"),
        };
        Ok(Tensor {
            dims: lengths(api, shape)?,
            data,
        })
    }
}

/// Copies the logical elements of a MIGraphX argument into host storage.
///
/// # Safety
///
/// The buffer must belong to a live, correctly typed host argument of this shape.
unsafe fn read_elements<T: Copy>(
    api: &Api,
    shape: Handle,
    buffer: *const T,
    count: usize,
) -> Result<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut standard = false;
    call!(api, shape_standard(&mut standard, shape))?;
    if standard {
        // SAFETY: MIGraphX reports a contiguous buffer of count elements.
        return Ok(unsafe { std::slice::from_raw_parts(buffer, count) }.to_vec());
    }
    (0..count)
        .map(|i| {
            let mut offset = 0;
            call!(api, shape_index(&mut offset, shape, i))?;
            // SAFETY: MIGraphX computes the buffer offset of this logical element.
            Ok(unsafe { *buffer.add(offset) })
        })
        .collect()
}

impl speech_acoustic::Graph for Graph {
    type Tensor = Tensor;

    fn devices(&self) -> &[String] {
        &self.devices
    }

    fn width(&self, i: usize) -> Result<usize> {
        self.inputs
            .get(i)
            .and_then(|(_, _, input)| input.dims.last().copied())
            .context("missing input time axis")
    }

    fn put_f32(&mut self, i: usize, data: &[f32]) -> Result<()> {
        let (_, _, input) = self.inputs.get_mut(i).context("missing input")?;
        let Data::Float(dst) = &mut input.data else {
            bail!("expected float input")
        };
        ensure!(dst.len() == data.len(), "unexpected input size");
        dst.copy_from_slice(data);
        Ok(())
    }

    fn scalar(&mut self, i: usize, v: i64) -> Result<()> {
        let (_, _, input) = self.inputs.get_mut(i).context("missing input")?;
        let Data::Integer(values) = &mut input.data else {
            bail!("expected integer input")
        };
        ensure!(values.len() == 1, "expected scalar input");
        values[0] = v;
        Ok(())
    }

    fn infer(&mut self) -> Result<()> {
        self.hip.select(self.index)?;
        let api = &self.api;
        let params = Owned::new(
            |p| call!(api, program_parameters_create(p)),
            api.program_parameters_destroy,
        )?;
        let mut args = Vec::with_capacity(self.inputs.len());
        for (name, shape, input) in &mut self.inputs {
            let buffer = match &mut input.data {
                Data::Float(v) => v.as_mut_ptr().cast(),
                Data::Integer(v) => v.as_mut_ptr().cast(),
            };
            let arg = Owned::new(
                |p| call!(api, argument_create(p, *shape, buffer)),
                api.argument_destroy,
            )?;
            call!(
                api,
                program_parameters_add(params.raw(), name.as_ptr(), arg.raw())
            )?;
            args.push(arg);
        }
        let outputs = Owned::new(
            |p| call!(api, program_run(p, self.program.raw(), params.raw())),
            api.arguments_destroy,
        )?;
        let mut count = 0;
        call!(api, arguments_size(&mut count, outputs.raw()))?;
        self.outputs = (0..count)
            .map(|i| {
                let mut arg = std::ptr::null_mut();
                call!(api, arguments_get(&mut arg, outputs.raw(), i))?;
                self.read_output(arg)
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    fn output(&self, i: usize) -> Result<Tensor> {
        self.outputs.get(i).cloned().context("missing graph output")
    }

    fn copy(&mut self, i: usize, t: &Tensor) -> Result<()> {
        let (_, _, input) = self.inputs.get_mut(i).context("missing input")?;
        input.copy_from(t)
    }

    fn carry(&mut self, start: usize) -> Result<()> {
        for i in start..self.inputs.len() {
            let output = self.outputs.get(i).context("missing state output")?;
            self.inputs[i].2.copy_from(output)?;
        }
        Ok(())
    }

    fn zero(&mut self, start: usize) -> Result<()> {
        for (_, _, input) in self
            .inputs
            .get_mut(start..)
            .context("invalid state offset")?
        {
            match &mut input.data {
                Data::Float(dst) => dst.fill(0.),
                Data::Integer(dst) => dst.fill(0),
            }
        }
        Ok(())
    }
}
