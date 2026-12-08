from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os

import cv2
import numpy as np
import sm

from .ImageDatasetReader import BagImageDatasetReader


def _detect(find_target, clear_images, sample):
    timestamp, image = sample
    image = np.ascontiguousarray(image, dtype=np.uint8)
    # Keep the image-only Eigen overload workaround used by serial extraction.
    try:
        success, observation = find_target(image)
    except (TypeError, RuntimeError) as exc:
        sm.logWarn(f"Image-only detection failed ({exc}); trying timestamp overload.")
        success, observation = find_target(timestamp, image)
    else:
        if success:
            observation.setTime(timestamp)
    if not success:
        return None
    if clear_images:
        observation.clearImage()
    return observation


def _init_worker(detect, get_image):
    # Only initialized in forked children. Neither the native detector (including
    # its camera geometry) nor the bag reader can be sent through a pickle queue.
    global _worker_detect, _worker_get_image
    _worker_detect, _worker_get_image = detect, get_image
    cv2.setNumThreads(1)


def _worker(item):
    sample = _worker_get_image(item) if _worker_get_image is not None else item
    return _worker_detect(sample)


def _parallel_results(dataset, detect, workers):
    # Bag readers can decode by record ID in each child, respecting the same
    # sorted/filtered view as readDataset(). Also accept iterator-only datasets.
    if type(dataset) is BagImageDatasetReader:
        get_image = dataset.getImage
        items = dataset.indices
    else:
        get_image = None
        items = dataset.readDataset()

    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork'),
                             initializer=_init_worker, initargs=(detect, get_image)) as pool:
        # Bound both decoded frames and out-of-order results, even on a slow first
        # image. One future per input reports a detection, a miss, or an exception
        # (including serialization errors and abrupt native worker exits).
        pending = deque()
        for item in items:
            pending.append(pool.submit(_worker, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def extractCornersFromDataset(dataset, detector, multithreading=False, numProcesses=None,
                              clearImages=True, noTransformation=False):
    print("Extracting calibration target corners")
    numImages = dataset.numImages()
    progress = sm.Progress2(numImages)
    progress.sample()
    find_target = detector.findTargetNoTransformation if noTransformation else detector.findTarget
    detect = partial(_detect, find_target, clearImages)

    if multithreading and 'fork' not in multiprocessing.get_all_start_methods():
        sm.logWarn("Parallel target extraction requires fork; extracting serially.")
        multithreading = False
    if multithreading and numImages:
        if not numProcesses:
            cpus = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                    else multiprocessing.cpu_count())
            numProcesses = max(1, cpus - 1)
        workers = min(numImages, numProcesses)
        print(f"Using {workers} target extraction process(es)")
        results = _parallel_results(dataset, detect, workers)
    else:
        results = map(detect, dataset.readDataset())

    observations = []
    processed = 0
    try:
        for processed, observation in enumerate(results, start=1):
            if observation is not None:
                observations.append(observation)
            progress.sample()
    finally:
        cv2.destroyAllWindows()

    if processed != numImages:
        raise RuntimeError(f"{dataset.topic}: expected {numImages} frames, processed {processed}")
    if not observations:
        sm.logFatal("No corners could be extracted for camera {0}! Check the calibration target configuration and dataset.".format(dataset.topic))
    else:
        print(f"\r  Extracted corners for {len(observations)} images (of {numImages} images)")
    return observations
