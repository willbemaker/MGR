from .ADB.manager import ADBManager
from .ADB_generate.manager import ADB_g_Manager
from .bare_llama.manager import bareLlamaManager
from .ADB_llama.manager import ADB_llama
from .ADB1.manager import ADBManager1
from .MSP.manager import MSPManager
from .DOC.manager import DOCManager
from .SEG.manager import SEGManager
from .OpenMax.manager import OpenMaxManager
from .KNNCL.manager import KNNCLManager
from .DE.manager import DEManager
method_map = {
                'ADB': ADBManager,
                'DA-ADB': ADBManager1,
                'ADB_generate': ADB_g_Manager,
                'bare_llama': bareLlamaManager,
                'ADB_llama': ADB_llama,
                'MSP': MSPManager,
                'DOC': DOCManager,
                'OpenMax': OpenMaxManager, 
                'ADB1': ADBManager1,
                'KNNCL': KNNCLManager,
                'SEG': SEGManager,
                'DE': DEManager
            }

