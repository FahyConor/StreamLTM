# -*- coding: utf-8 -*-
"""
Created on Thu Feb  4 10:50:57 2021

@author: conor
"""
import math 

class MicroCluster:
    
    def __init__(self,T,dim):
        self.dimensions = dim
        self.lastEdit = T
        self.N = 0
        self.members = []
        self.LS = [0 for x in range(dim)]
        self.SS = [0 for x in range(dim)]
        
    def printMC(self):
        print("MC has ", self.dimensions, " dimensions")
        print("Last edited at time ", self.lastEdit)
        print("It has ", self.N, " members:")
        print(self.members)
        print("LS :")
        print(self.LS)
        print("SS :")
        print(self.SS)   
        
    def getCentre(self):
        return [x / self.N for x in self.LS]
    
    def getRadius(self):
        # Radius = the largest per-dimension standard deviation of the points
        # summarised by this micro-cluster, computed from the CF sums:
        #     var_i = SS_i / N - (LS_i / N)^2      (population variance)
        # BUGFIX: the original code had `return max` *inside* the loop, so it
        # only ever looked at dimension 0. The return is now after the loop so
        # every dimension is considered. We also clamp the variance at 0 before
        # the sqrt: in exact arithmetic the variance is non-negative, but
        # floating-point round-off can produce a tiny negative value, which
        # would make math.sqrt raise a ValueError.
        max_std = 0.0
        for i in range(self.dimensions):
            variance = self.SS[i] / self.N - (self.LS[i] / self.N) ** 2
            std = math.sqrt(max(variance, 0.0))
            if std > max_std:
                max_std = std
        return max_std
    
    @staticmethod
    def canMerge(A, B, eps):
        merge = False
        #print("Can I merge?")
        t = 0 # just a temp, micro-clusters so time == 0
        temp = MicroCluster(t, B.dimensions)
        temp.merge(A,t)
        temp.merge(B,t)
        #temp.printMC()
        r = temp.getRadius() 
        #print("radius ", r, " eps ", 1-eps)
        if(r <= (1-eps)):
           merge = True ;
        #print(merge)
        return merge
        
    def merge(self, otherMC, t):
        self.lastEdit  = t
        self.N += otherMC.N 
        self.members.extend(otherMC.members)   
        self.LS = [(a + b) for a, b in zip(self.LS, otherMC.LS)]
        self.SS = [(a + b) for a, b in zip(self.SS, otherMC.SS)]
        rad = self.getRadius()
        #print(rad)
        
    def densityReachable(self, other,eps):
        a = self.getCentre()
        b = other.getCentre()
        sim = 0
        isDR = False ;
        for i in range(len(a)):          
           c = (a[i] - b[i])**2
           sim += c
        sim = math.sqrt(sim)
       # print("simil is ", sim, " test is ", 1-eps)
        if sim < (eps):
           isDR = True
        #print(isDR)
        return sim, isDR
        
        